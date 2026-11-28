#pragma once

#include "Components/ActorComponent.h"
#include "MetaHumanArmCorrectives.generated.h"

class USkeletalMeshComponent;

USTRUCT(BlueprintType)
struct FMetaHumanArmCorrectivePose
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FName Morph;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FQuat Elbow = FQuat::Identity;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FQuat Wrist = FQuat::Identity;
};

USTRUCT(BlueprintType)
struct FMetaHumanArmCorrectiveSide
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FName UpperArm;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FName Forearm;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FName Hand;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FMetaHumanArmCorrectivePose Neutral;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    TArray<FMetaHumanArmCorrectivePose> Samples;
};

/** Owns only the configured morph weights and drives them from finalized body bones. */
UCLASS(ClassGroup=(Animation), meta=(BlueprintSpawnableComponent))
class CREATEMETAHUMANRUNTIME_API UMetaHumanArmCorrectives : public UActorComponent
{
    GENERATED_BODY()

public:
    UMetaHumanArmCorrectives();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    FName BodyComponentName = TEXT("Body");
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives")
    TArray<FMetaHumanArmCorrectiveSide> Arms;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Arm Correctives", meta=(ClampMin="1.0"))
    float RadiusDegrees = 50.f;

    /** Returns the calculated weights for a posed body component. */
    UFUNCTION(BlueprintCallable, Category="Arm Correctives")
    TMap<FName, float> EvaluateWeights(USkeletalMeshComponent* Body) const;

protected:
    virtual void BeginPlay() override;
    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
    TWeakObjectPtr<USkeletalMeshComponent> BoundBody;
    FDelegateHandle BoneDelegate;
    TMap<FName, float> PreviousWeights;
    void BindBody();
    void UnbindBody();
    void UpdateMorphs();
};
