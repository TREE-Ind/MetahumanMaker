"""Configure the runtime component from verified arm pose calibration."""


def configure(component, calibration):
    import unreal

    def pose(name, rotations):
        elbow,wrist=rotations
        return unreal.MetaHumanArmCorrectivePose(morph=name,elbow=unreal.Quat(*elbow),wrist=unreal.Quat(*wrist))

    arms=[]
    for side in ('l','r'):
        row=calibration[side]
        arms.append(unreal.MetaHumanArmCorrectiveSide(
            upper_arm='upperarm_'+side,forearm='lowerarm_'+side,hand='hand_'+side,
            neutral=pose('None',row['neutral']),
            samples=[pose(name,value) for name,value in row['samples'].items()]))
    component.set_editor_property('arms',arms)
