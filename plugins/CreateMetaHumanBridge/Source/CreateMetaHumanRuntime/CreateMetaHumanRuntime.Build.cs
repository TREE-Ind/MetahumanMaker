using UnrealBuildTool;

public class CreateMetaHumanRuntime : ModuleRules
{
    public CreateMetaHumanRuntime(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
    }
}
