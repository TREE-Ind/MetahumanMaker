#include "CreateMHCharacterLibrary.h"

#include "Animation/MorphTarget.h"
#include "Components/ExternalMorphSet.h"
#include "Components/SkeletalMeshComponent.h"
#include "Containers/Ticker.h"
#include "Dom/JsonObject.h"
#include "Editor.h"
#include "Engine/Blueprint.h"
#include "Engine/SCS_Node.h"
#include "Engine/SimpleConstructionScript.h"
#include "MetaHumanArmCorrectives.h"
#include "MetaHumanCharacter.h"
#include "MetaHumanCharacterEditorActorInterface.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "Modules/ModuleManager.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "RenderingThread.h"
#include "Serialization/JsonSerializer.h"
#include "Subsystems/AssetEditorSubsystem.h"
#include "UObject/MetaData.h"
#include "UObject/StrongObjectPtr.h"

namespace
{
constexpr TCHAR AssemblyKey[] = TEXT("MetaHumanMaker.CurlAssembly");
constexpr TCHAR MeshKey[] = TEXT("MetaHumanMaker.CurlBody");
constexpr TCHAR CalibrationKey[] = TEXT("MetaHumanMaker.CurlCalibration");
constexpr int32 MorphSetID = 197530821;
constexpr float MatchTolerance = .002f; // Centimeters.

UMetaHumanArmCorrectives* FindDriver(const UBlueprint* Assembly)
{
    if (!Assembly || !Assembly->SimpleConstructionScript) return nullptr;
    for (const USCS_Node* Node : Assembly->SimpleConstructionScript->GetAllNodes())
    {
        if (auto* Driver = Cast<UMetaHumanArmCorrectives>(Node->ComponentTemplate)) return Driver;
    }
    return nullptr;
}

struct FPreviewCorrectives
{
    TWeakObjectPtr<USkeletalMeshComponent> Body;
    TWeakObjectPtr<USkeletalMesh> Mesh;
    TStrongObjectPtr<UMetaHumanArmCorrectives> Driver;
    TSharedPtr<FExternalMorphSet> MorphSet;
    TArray<FName> Names;
    TArray<int32> DeltaCounts;
    FDelegateHandle Finalized;

    ~FPreviewCorrectives()
    {
        if (auto* Component = Body.Get())
        {
            Component->UnregisterOnBoneTransformsFinalizedDelegate(Finalized);
            if (Component->HasExternalMorphSet(0, MorphSetID))
            {
                Component->RemoveExternalMorphSet(0, MorphSetID);
                Component->RefreshExternalMorphTargetWeights(false);
            }
        }
        if (MorphSet) ReleaseResourceAndFlush(&MorphSet->MorphBuffers);
    }

    void Update()
    {
        auto* Component = Body.Get();
        const auto* PoseDriver = Driver.Get();
        if (!Component || !PoseDriver || Component->GetSkeletalMeshAsset() != Mesh.Get() ||
            !Component->IsValidExternalMorphSetLODIndex(0)) return;
        auto& WeightData = Component->GetExternalMorphWeights(0);
        auto* SetWeights = WeightData.MorphSets.Find(MorphSetID);
        if (!SetWeights || SetWeights->Weights.Num() != Names.Num()) return;
        const auto Weights = PoseDriver->EvaluateWeights(Component);
        for (int32 Index = 0; Index < Names.Num(); ++Index)
            SetWeights->Weights[Index] = Weights.FindRef(Names[Index]);
        WeightData.UpdateNumActiveMorphTargets();
    }
};

bool ReadPose(const FJsonObject& Container, const FString& Name, FMetaHumanArmCorrectivePose& Pose)
{
    const TArray<TSharedPtr<FJsonValue>>* Rotations = nullptr;
    if (!Container.TryGetArrayField(Name, Rotations) || Rotations->Num() != 2) return false;
    FQuat Values[2];
    for (int32 Index = 0; Index < 2; ++Index)
    {
        const auto& Rotation = (*Rotations)[Index];
        if (Rotation->Type != EJson::Array || Rotation->AsArray().Num() != 4) return false;
        double Parts[4];
        for (int32 Axis = 0; Axis < 4; ++Axis)
            if (!Rotation->AsArray()[Axis]->TryGetNumber(Parts[Axis]) || !FMath::IsFinite(Parts[Axis])) return false;
        Values[Index] = FQuat(Parts[0], Parts[1], Parts[2], Parts[3]);
        if (FMath::Abs(Values[Index].SizeSquared() - 1.) > .01) return false;
        Values[Index].Normalize();
    }
    Pose.Elbow = Values[0];
    Pose.Wrist = Values[1];
    return true;
}

bool SetPreviewCalibration(UMetaHumanArmCorrectives& Driver, const FString& Json)
{
    if (Json.IsEmpty()) return true;
    TSharedPtr<FJsonObject> Data;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Data) || !Data) return false;
    for (auto& Arm : Driver.Arms)
    {
        const TSharedPtr<FJsonObject>* Side = nullptr;
        const TSharedPtr<FJsonObject>* Samples = nullptr;
        if (!Data->TryGetObjectField(Arm.Forearm.ToString(), Side) ||
            !(*Side)->TryGetObjectField(TEXT("samples"), Samples) ||
            !ReadPose(**Side, TEXT("neutral"), Arm.Neutral)) return false;
        for (auto& Sample : Arm.Samples)
            if (!ReadPose(**Samples, Sample.Morph.ToString(), Sample)) return false;
    }
    return true;
}

FIntVector PositionCell(const FVector3f& Position)
{
    return FIntVector(FMath::FloorToInt(Position.X / MatchTolerance),
                      FMath::FloorToInt(Position.Y / MatchTolerance),
                      FMath::FloorToInt(Position.Z / MatchTolerance));
}

bool BuildPreview(FPreviewCorrectives& Entry, USkeletalMeshComponent* Body, USkeletalMesh* Source)
{
    auto* Mesh = Body->GetSkeletalMeshAsset();
    const auto* SrcRender = Source->GetResourceForRendering();
    const auto* DstRender = Mesh->GetResourceForRendering();
    if (!SrcRender || !DstRender || SrcRender->LODRenderData.IsEmpty() || DstRender->LODRenderData.IsEmpty()) return false;
    const auto& SrcLOD = SrcRender->LODRenderData[0];
    const auto& DstLOD = DstRender->LODRenderData[0];
    const auto& SrcPositions = SrcLOD.StaticVertexBuffers.PositionVertexBuffer;
    const auto& DstPositions = DstLOD.StaticVertexBuffers.PositionVertexBuffer;
    TMap<FIntVector, TArray<int32>> SourceCells;
    for (uint32 Index = 0; Index < SrcPositions.GetNumVertices(); ++Index)
        SourceCells.FindOrAdd(PositionCell(SrcPositions.VertexPosition(Index))).Add(Index);

    // Render vertices can split at UV seams. Give every coincident preview
    // vertex the same correction, including duplicates with no assembly twin.
    TArray<TArray<int32>> Matches;
    Matches.SetNum(DstPositions.GetNumVertices());
    for (int32 Index = 0; Index < Matches.Num(); ++Index)
    {
        const FVector3f Position = DstPositions.VertexPosition(Index);
        const FIntVector Cell = PositionCell(Position);
        for (int32 X = -1; X <= 1; ++X)
            for (int32 Y = -1; Y <= 1; ++Y)
                for (int32 Z = -1; Z <= 1; ++Z)
                    if (const auto* Candidates = SourceCells.Find(Cell + FIntVector(X, Y, Z)))
                        for (int32 Candidate : *Candidates)
                            if (FVector3f::DistSquared(Position, SrcPositions.VertexPosition(Candidate)) < FMath::Square(MatchTolerance))
                                Matches[Index].Add(Candidate);
    }

    TArray<UMorphTarget*> Targets;
    for (const auto& Arm : Entry.Driver->Arms)
    {
        for (const auto& Sample : Arm.Samples)
        {
            const auto* SourceMorph = Source->FindMorphTarget(Sample.Morph);
            if (!SourceMorph || !SourceMorph->HasDataForLOD(0)) return false;
            const auto SourceDeltas = SourceMorph->GetMorphTargetDeltas(0);
            TMap<int32, const FMorphTargetDelta*> ByVertex;
            for (const auto& Delta : SourceDeltas) ByVertex.Add(Delta.SourceIdx, &Delta);
            auto* Target = NewObject<UMorphTarget>(GetTransientPackage());
            Target->BaseSkelMesh = Mesh;
            auto& Model = Target->GetMorphLODModels().AddDefaulted_GetRef();
            Model.NumBaseMeshVerts = Matches.Num();
            TSet<int32> MatchedSource;
            for (int32 Index = 0; Index < Matches.Num(); ++Index)
            {
                const FMorphTargetDelta* Nearest = nullptr;
                float Distance = TNumericLimits<float>::Max();
                for (int32 Candidate : Matches[Index])
                {
                    if (const auto* Delta = ByVertex.FindRef(Candidate))
                    {
                        MatchedSource.Add(Candidate);
                        const float Error = FVector3f::DistSquared(DstPositions.VertexPosition(Index), SrcPositions.VertexPosition(Candidate));
                        if (Error < Distance) { Distance = Error; Nearest = Delta; }
                    }
                }
                if (!Nearest) continue;
                auto& Delta = Model.Vertices.Add_GetRef(*Nearest);
                Delta.SourceIdx = Index;
                for (int32 SectionIndex = 0; SectionIndex < DstLOD.RenderSections.Num(); ++SectionIndex)
                {
                    const auto& Section = DstLOD.RenderSections[SectionIndex];
                    if (Delta.SourceIdx >= Section.BaseVertexIndex && Delta.SourceIdx < Section.BaseVertexIndex + Section.NumVertices)
                    {
                        Model.SectionIndices.AddUnique(SectionIndex);
                        break;
                    }
                }
            }
            if (Model.Vertices.IsEmpty() || MatchedSource.Num() < .95f * SourceDeltas.Num()) return false;
            Model.NumVertices = Model.Vertices.Num();
            Entry.Names.Add(Sample.Morph);
            Entry.DeltaCounts.Add(Model.NumVertices);
            Targets.Add(Target);
        }
    }
    if (Targets.IsEmpty()) return false;
    auto Set = MakeShared<FExternalMorphSet>();
    Set->Name = TEXT("MetaHuman Maker Arm Correctives");
    auto& Buffers = Set->MorphBuffers;
    Buffers.InitMorphResources(GMaxRHIShaderPlatform, DstLOD.RenderSections, Targets, Matches.Num(), 0, .001f);
    if (!Buffers.IsMorphCPUDataValid() || !Buffers.GetNumBatches() || Buffers.GetNumMorphs() != Targets.Num()) return false;
    BeginInitResource(&Buffers);
    Body->AddExternalMorphSet(0, MorphSetID, Set);
    Body->RefreshExternalMorphTargetWeights(false);
    Entry.Body = Body;
    Entry.Mesh = Mesh;
    Entry.MorphSet = MoveTemp(Set);
    Entry.Finalized = Body->RegisterOnBoneTransformsFinalizedDelegate(
        FOnBoneTransformsFinalizedMultiCast::FDelegate::CreateRaw(&Entry, &FPreviewCorrectives::Update));
    Entry.Update();
    Body->MarkRenderDynamicDataDirty();
    return true;
}

class FCreateMetaHumanBridgeModule : public IModuleInterface
{
public:
    TMap<TWeakObjectPtr<USkeletalMeshComponent>, TUniquePtr<FPreviewCorrectives>> Previews;
    TMap<TWeakObjectPtr<USkeletalMeshComponent>, TWeakObjectPtr<USkeletalMesh>> Failed;
    FTSTicker::FDelegateHandle TickHandle;

    void StartupModule() override
    {
        TickHandle = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateRaw(this, &FCreateMetaHumanBridgeModule::Tick), .2f);
    }

    void ShutdownModule() override
    {
        FTSTicker::GetCoreTicker().RemoveTicker(TickHandle);
        Previews.Empty();
    }

    bool Tick(float)
    {
        if (!GEditor || IsGarbageCollecting() || IsEngineExitRequested()) return true;
        auto* Assets = GEditor->GetEditorSubsystem<UAssetEditorSubsystem>();
        auto* Characters = GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>();
        if (!Assets || !Characters) return true;
        TSet<TWeakObjectPtr<USkeletalMeshComponent>> Current;
        for (UObject* Object : Assets->GetAllEditedAssets())
        {
            auto* Character = Cast<UMetaHumanCharacter>(Object);
            if (!Character || !Characters->IsObjectAddedForEditing(Character)) continue;
            auto& Metadata = Character->GetPackage()->GetMetaData();
            const FString AssemblyPath = Metadata.GetValue(Character, AssemblyKey);
            const FString MeshPath = Metadata.GetValue(Character, MeshKey);
            const FString Calibration = Metadata.GetValue(Character, CalibrationKey);
            if (AssemblyPath.IsEmpty() || MeshPath.IsEmpty()) continue;
            Characters->ForEachCharacterActor(Character, [&](TScriptInterface<IMetaHumanCharacterEditorActorInterface> Actor)
            {
                auto* Body = const_cast<USkeletalMeshComponent*>(NotNullGet(Actor->GetBodyComponent()));
                auto* Mesh = Body ? Body->GetSkeletalMeshAsset() : nullptr;
                if (!Mesh || !Body->IsRegistered() || !Body->GetWorld() || Body->GetWorld()->IsGameWorld()) return;
                Current.Add(Body);
                if (auto* Existing = Previews.Find(Body))
                {
                    if ((*Existing)->Mesh.Get() == Mesh && (*Existing)->Driver.IsValid() && Body->HasExternalMorphSet(0, MorphSetID)) return;
                    Previews.Remove(Body);
                }
                if (Failed.FindRef(Body).Get() == Mesh || Mesh->IsCompiling()) return;
                auto* Assembly = LoadObject<UBlueprint>(nullptr, *AssemblyPath);
                auto* Source = LoadObject<USkeletalMesh>(nullptr, *MeshPath);
                if (Source && Source->IsCompiling()) return;
                auto* Driver = FindDriver(Assembly);
                auto Entry = MakeUnique<FPreviewCorrectives>();
                if (Driver && Source)
                {
                    Entry->Driver.Reset(NewObject<UMetaHumanArmCorrectives>());
                    Entry->Driver->Arms = Driver->Arms;
                    Entry->Driver->RadiusDegrees = Driver->RadiusDegrees;
                    if (SetPreviewCalibration(*Entry->Driver, Calibration) && BuildPreview(*Entry, Body, Source))
                    {
                        Previews.Add(Body, MoveTemp(Entry));
                        return;
                    }
                }
                Failed.Add(Body, Mesh);
            });
        }
        for (auto It = Previews.CreateIterator(); It; ++It)
            if (!Current.Contains(It.Key())) It.RemoveCurrent();
        for (auto It = Failed.CreateIterator(); It; ++It)
            if (!Current.Contains(It.Key())) It.RemoveCurrent();
        return true;
    }
};
}

IMPLEMENT_MODULE(FCreateMetaHumanBridgeModule, CreateMetaHumanBridge)

bool UCreateMHCharacterLibrary::LinkCreatorArmCorrectives(UObject* Object, UBlueprint* Assembly, USkeletalMesh* Body)
{
    auto* Character = Cast<UMetaHumanCharacter>(Object);
    auto* Driver = FindDriver(Assembly);
    if (!Character || !Driver || !Body || Driver->Arms.IsEmpty()) return false;
    for (const auto& Arm : Driver->Arms)
        for (const auto& Sample : Arm.Samples)
            if (!Body->FindMorphTarget(Sample.Morph)) return false;
    Character->Modify();
    auto& Metadata = Character->GetPackage()->GetMetaData();
    Metadata.SetValue(Character, AssemblyKey, *Assembly->GetPathName());
    Metadata.SetValue(Character, MeshKey, *Body->GetPathName());
    Character->MarkPackageDirty();
    auto& Module = FModuleManager::GetModuleChecked<FCreateMetaHumanBridgeModule>(TEXT("CreateMetaHumanBridge"));
    Module.Failed.Empty();
    return true;
}

FString UCreateMHCharacterLibrary::InspectCreatorArmCorrectives(UObject* Object)
{
    const auto Result = MakeShared<FJsonObject>();
    auto* Character = Cast<UMetaHumanCharacter>(Object);
    auto* Subsystem = GEditor ? GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>() : nullptr;
    if (!Character || !Subsystem || !Subsystem->IsObjectAddedForEditing(Character)) return TEXT("{}");
    const auto& Module = FModuleManager::GetModuleChecked<FCreateMetaHumanBridgeModule>(TEXT("CreateMetaHumanBridge"));
    auto& Metadata = Character->GetPackage()->GetMetaData();
    Result->SetStringField(TEXT("assembly"), Metadata.GetValue(Character, AssemblyKey));
    Result->SetBoolField(TEXT("creator_calibrated"), !Metadata.GetValue(Character, CalibrationKey).IsEmpty());
    TArray<TSharedPtr<FJsonValue>> Actors;
    Subsystem->ForEachCharacterActor(Character, [&](TScriptInterface<IMetaHumanCharacterEditorActorInterface> Actor)
    {
        auto* Body = const_cast<USkeletalMeshComponent*>(NotNullGet(Actor->GetBodyComponent()));
        const auto Row = MakeShared<FJsonObject>();
        Row->SetStringField(TEXT("body"), Body->GetPathName());
        Row->SetNumberField(TEXT("lod"), Body->GetPredictedLODLevel());
        Row->SetBoolField(TEXT("visible"), Body->IsVisible());
        if (const auto* Entry = Module.Previews.Find(Body))
        {
            const auto Targets = MakeShared<FJsonObject>();
            const auto Weights = MakeShared<FJsonObject>();
            const auto* Set = Body->GetExternalMorphWeights(0).MorphSets.Find(MorphSetID);
            for (int32 Index = 0; Index < (*Entry)->Names.Num(); ++Index)
            {
                const FString Name = (*Entry)->Names[Index].ToString();
                Targets->SetNumberField(Name, (*Entry)->DeltaCounts[Index]);
                if (Set && Set->Weights.IsValidIndex(Index)) Weights->SetNumberField(Name, Set->Weights[Index]);
            }
            Row->SetObjectField(TEXT("targets"), Targets);
            Row->SetObjectField(TEXT("weights"), Weights);
            Row->SetBoolField(TEXT("gpu_ready"), (*Entry)->MorphSet->MorphBuffers.IsRHIInitialized());
        }
        Row->SetBoolField(TEXT("transfer_failed"), Module.Failed.Contains(Body));
        Actors.Add(MakeShared<FJsonValueObject>(Row));
    });
    Result->SetArrayField(TEXT("actors"), Actors);
    FString Json;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
    return Json;
}

USkeletalMeshComponent* UCreateMHCharacterLibrary::GetCreatorDrivingMesh(UObject* Object)
{
    auto* Character = Cast<UMetaHumanCharacter>(Object);
    auto* Subsystem = GEditor ? GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>() : nullptr;
    if (!Character || !Subsystem || !Subsystem->IsObjectAddedForEditing(Character)) return nullptr;
    auto* Actor = Subsystem->GetInvisibleDrivingActor(Character).Get();
    return Actor ? Actor->GetSkeletalMeshComponent() : nullptr;
}
