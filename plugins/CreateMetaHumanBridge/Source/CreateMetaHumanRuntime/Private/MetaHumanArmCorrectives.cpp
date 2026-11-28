#include "MetaHumanArmCorrectives.h"

#include "Components/SkeletalMeshComponent.h"
#include "GameFramework/Actor.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, CreateMetaHumanRuntime)

namespace
{
double PoseDistance(const FMetaHumanArmCorrectivePose& A, const FMetaHumanArmCorrectivePose& B)
{
    const double Elbow = FMath::RadiansToDegrees(A.Elbow.AngularDistance(B.Elbow));
    const double Wrist = .65 * FMath::RadiansToDegrees(A.Wrist.AngularDistance(B.Wrist));
    return FMath::Sqrt(Elbow * Elbow + Wrist * Wrist);
}
}

TMap<FName, float> UMetaHumanArmCorrectives::EvaluateWeights(USkeletalMeshComponent* Body) const
{
    TMap<FName, float> Weights;
    if (!Body || !FMath::IsFinite(RadiusDegrees) || RadiusDegrees <= 0.f) return Weights;
    for (const auto& Arm : Arms)
    {
        for (const auto& Sample : Arm.Samples) Weights.Add(Sample.Morph, 0.f);
        if (Arm.Samples.IsEmpty() || Body->GetBoneIndex(Arm.UpperArm) == INDEX_NONE ||
            Body->GetBoneIndex(Arm.Forearm) == INDEX_NONE || Body->GetBoneIndex(Arm.Hand) == INDEX_NONE) continue;
        const FQuat Upper = Body->GetSocketTransform(Arm.UpperArm, RTS_Component).GetRotation();
        const FQuat Forearm = Body->GetSocketTransform(Arm.Forearm, RTS_Component).GetRotation();
        const FQuat Hand = Body->GetSocketTransform(Arm.Hand, RTS_Component).GetRotation();
        FMetaHumanArmCorrectivePose Pose;
        Pose.Elbow = (Upper.Inverse() * Forearm).GetNormalized();
        Pose.Wrist = (Forearm.Inverse() * Hand).GetNormalized();
        double Separation = TNumericLimits<double>::Max();
        for (const auto& Sample : Arm.Samples) Separation = FMath::Min(Separation, PoseDistance(Arm.Neutral, Sample));
        if (Separation < 1.) continue;
        double Gate = FMath::Clamp((PoseDistance(Pose, Arm.Neutral) - .35 * Separation) / (.45 * Separation), 0., 1.);
        Gate = Gate * Gate * (3. - 2. * Gate);
        if (Gate <= 0.) continue;
        TArray<double, TInlineAllocator<8>> Values;
        double Total = 0., Peak = 0., Nearest = TNumericLimits<double>::Max();
        int32 Closest = INDEX_NONE;
        for (int32 Index = 0; Index < Arm.Samples.Num(); ++Index)
        {
            const double Distance = PoseDistance(Pose, Arm.Samples[Index]);
            if (Distance < Nearest) { Nearest = Distance; Closest = Index; }
            const double Ratio = FMath::Min(Distance / RadiusDegrees, 1.);
            const double Kernel = FMath::Pow(1. - Ratio, 4.) * (1. + 4. * Ratio);
            const double Value = Kernel / FMath::Max(Distance * Distance, 1.e-6);
            Values.Add(Value);
            Total += Value;
            Peak = FMath::Max(Peak, Kernel);
        }
        if (Nearest < .001 && Closest != INDEX_NONE) Weights[Arm.Samples[Closest].Morph] = Gate;
        else if (Total > 0.)
            for (int32 Index = 0; Index < Arm.Samples.Num(); ++Index)
                Weights[Arm.Samples[Index].Morph] = Gate * Peak * Values[Index] / Total;
    }
    return Weights;
}

UMetaHumanArmCorrectives::UMetaHumanArmCorrectives()
{
    PrimaryComponentTick.bCanEverTick = true;
    PrimaryComponentTick.TickGroup = TG_PostPhysics;
}

void UMetaHumanArmCorrectives::BeginPlay()
{
    Super::BeginPlay();
    BindBody();
}

void UMetaHumanArmCorrectives::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
    Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
    BindBody();
}

void UMetaHumanArmCorrectives::BindBody()
{
    if (auto* Body = BoundBody.Get(); Body && Body->IsRegistered() && Body->GetSkeletalMeshAsset()) return;
    UnbindBody();
    TInlineComponentArray<USkeletalMeshComponent*> Components(GetOwner());
    for (auto* Body : Components)
    {
        if (Body->GetFName() != BodyComponentName || !Body->IsRegistered() || !Body->GetSkeletalMeshAsset()) continue;
        BoundBody = Body;
        BoneDelegate = Body->RegisterOnBoneTransformsFinalizedDelegate(
            FOnBoneTransformsFinalizedMultiCast::FDelegate::CreateUObject(this, &UMetaHumanArmCorrectives::UpdateMorphs));
        UpdateMorphs();
        break;
    }
}

void UMetaHumanArmCorrectives::UpdateMorphs()
{
    auto* Body = BoundBody.Get();
    if (!Body) return;
    const auto Weights = EvaluateWeights(Body);
    for (const auto& Previous : PreviousWeights)
        if (!Weights.Contains(Previous.Key)) Body->SetMorphTarget(Previous.Key, 0.f);
    for (const auto& Weight : Weights) Body->SetMorphTarget(Weight.Key, Weight.Value);
    PreviousWeights = Weights;
}

void UMetaHumanArmCorrectives::UnbindBody()
{
    if (auto* Body = BoundBody.Get())
    {
        Body->UnregisterOnBoneTransformsFinalizedDelegate(BoneDelegate);
        for (const auto& Weight : PreviousWeights) Body->SetMorphTarget(Weight.Key, 0.f);
    }
    PreviousWeights.Reset();
    BoundBody.Reset();
    BoneDelegate.Reset();
}

void UMetaHumanArmCorrectives::EndPlay(const EEndPlayReason::Type Reason)
{
    UnbindBody();
    Super::EndPlay(Reason);
}
