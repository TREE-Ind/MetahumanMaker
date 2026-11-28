# Agents and automation

[README](../README.md) · [Installation](installation.md) · [Architecture](development.md#architecture)

MetaHuman Maker supplies character-authoring operations, saved project state and asynchronous worker/native jobs. Connect your own trusted agent through Blender MCP or another Blender Python execution bridge. No LLM, hosted chat service or universal agent endpoint is bundled.

## The operating loop

**Inspect → propose an edit → invoke the add-on → observe the job → review the result → apply/save.**

Use the same operators and project roles as the artist-facing UI. Keep the accepted character available for direct editing. Visual review is still part of the work: inspect front/profile/back, then representative expressions before accepting a rigged result.

### Inspect the current project

Execute inside Blender:

```python
import bpy, json

scene = bpy.context.scene
s, f = scene.cm_settings, scene.cm_features
print(json.dumps({
    'character': s.character_name,
    'status': s.status,
    'source': s.source.name if s.source else None,
    'head': s.result.name if s.result else None,
    'body': f.body_result.name if f.body_result else None,
    'body_editing': f.body_editing,
    'native_character': f.unreal_character,
}))
```

### Import a source

Configure the reference library and worker first. Set `source_path` to the absolute path of your source mesh, then:

```python
import bpy

bpy.ops.cm.import_mesh(
    filepath=source_path,
    role='source',
    prepare_workflow=True,
    wrap_mode='FULL_BODY',
    placement='AUTO',
)
```

Choose head/full-body scope to match the reference and review alignment before wrapping. An import operator succeeding does not establish likeness or fit quality.

### Fit an independently sourced head and body

Keep the aligned detailed head in the source role and choose a separate aligned full-body scan under **Refine → Head and Body Scan Fit**. The tool uses the accepted native head and body, the fitted eyes, and the full-body scan. Read the report from the Blender Text datablock after each call.

```python
import bpy, json

bpy.ops.cm.fit_two_source_collar(mode='AUDIT', body_scan='Aligned Body Scan')
report = json.loads(bpy.data.texts['Two Source Fit Report'].as_string())
```

Use `PREVIEW` to evaluate a collar candidate, `FIT` to apply a verified collar fit, and `HANDS` or `FEET` to fit the extremities. Use `THROAT` for a localized under-chin correction against the body scan when the collar already meets but the visible transition still folds. Track `accepted` and `applied` separately. The worker report contains measured candidates and the native receipt records the seam check and any local backtracking performed when applying the result.

Use `CONTINUITY` when the rear neck, traps or under-jaw still show a ridge after the native collar meets. The operator fits the connected geometry to the full-body scan, reports scan error and the normal angle across the rear seam, and aligns the subdivided head boundary with the body rim. The dense scan layer defers to the full-body scan through the collar.

Use `LATERAL` for folds below the ears after the collar fit. The solver compares neck widths against lateral scan sections and holds the native collar rim fixed. Use `JAW_REVIEW` after the neutral fit to refine the single jaw-open pose in Blender Expression Check. That correction is bound to the fitted neutral head and applies only to the preview. Review from both profiles and return to Neutral before delivery.

Use `MANDIBLE` to refine the chin and jawline from the aligned detailed head scan. The operator measures the underside at fixed scan stations and checks the transition against the full-body scan. It preserves the native collar rim and carries the existing sculpt detail with the change. Recheck the neutral sculpt from both profiles before refreshing `JAW_REVIEW`.

Use `JAW_CONTOUR` with an editable projected sculpt to match the visible lower jaw edge and side planes. The operator measures the point where the jaw turns into the underside, fits the native and dense surfaces, and backs out new dense-skin contacts. Review the saved result from the front, both profiles and the back before updating the rig.

Follow with `JAW_CORNERS` for residual ridges on the side of the jaw. This pass measures each side of the detailed scan at fixed stations and keeps the fitted jaw height and throat in place.

Use `JAW_SURFACE` for a localized pass along the jawline and underside. It uses the detailed scan for the native jaw and reduces excessive dense-sculpt offsets using the matching subdivision as a guide. The ears, upper face, and collar attachment stay pinned.

Use `PROFILE` to fit the back of the skull and the upper neck when the aligned scans disagree there. This pass measures the skull against the detailed head, follows the full-body scan into the shoulders, and uses the front neck below the jaw turn to check the transition. It preserves the native collar rim.

Use `PROFILE_THROAT` for a smaller follow-up below the jaw turn once the skull and neck profile is seated. The pass uses the same two scans and checks the wider profile before accepting the local adjustment.

Use `PROFILE_SIDES` to refine the side planes of the neck and heal a sharp temple crease. It registers the side scans to the current rear neck profile, fits widths at fixed stations, and can rebuild a narrow temporal strip from the native rest surface. The report includes the measured profile residuals, the crease curvature, and the collision check.

Use `NECK_RELIEF` with an editable projected sculpt after the neck profile fits. It transfers measured surface relief from the detailed head and body scans to the native mesh and dense sculpt through a shared neck chart. The native collar stays pinned, and the report checks both surfaces for coverage and new intersections.

Use `NECK_FORM` when the larger neck shape still differs from the detailed head. It fits the exposed neck to the detailed scan and uses a shared deformation through the upper torso to keep the collar connected. The report gives the measured fit and the maximum movement on the body side of that transition.

Use `NECK_ANATOMY` to match the exposed neck to the aligned detailed scan on both the native head and dense sculpt. The fit uses surface positions and normals to recover the throat and muscle contours, with the neck and collar fitted together. The report gives the source distance on both surfaces and the maximum collar movement.

Use `NECK_TRANSITION` to continue the detailed head scan into the aligned body scan across the neck, clavicles, and upper traps. It fits the shared cross sections and smooths the attachment on the native mesh before transferring its motion to the dense sculpt. The report includes cross-section error and the rear seam angle.

Use `TRAPEZIUS` to fit the broader shoulder rise and preserve its alignment with the nape and throat. The solver measures shoulder height from above and samples the nape and throat at fixed heights. The detailed scan guides the inner traps, with support from the full-body scan toward the back and outer shoulders.

Use `COLLAR_LANDMARKS` to restore the clavicle and shoulder-cap geometry from the aligned full-body scan and refine the neck surface against the detailed head scan. It checks fit in both regions, preserves the head and body attachment, and carries the accepted deformation into the dense sculpt. In the collar region it reduces old projected relief that would otherwise obscure the new fit.

### Make an anatomical body change

Start in a project with an accepted body, configured bridge and installed native body data:

```python
import bpy

f = bpy.context.scene.cm_features
f.body_backend = 'NATIVE'
bpy.ops.cm.feature(action='BODY_PREVIEW')
```

In a subsequent agent request, set the desired position:

```python
f = bpy.context.scene.cm_features
next(c for c in f.body_controls if c.key == 'gender').value = 0.7
```

The native **Masculine ↔ Feminine** axis is absolute: negative masculine, positive feminine. Other measurement adjustments are relative to the current pass baseline. Poll between bridge requests:

```python
from create_metahuman import native_body

print(native_body.can_apply())
```

Once ready, inspect the silhouette. Apply only the intended result:

```python
import bpy

bpy.ops.cm.feature(action='BODY_APPLY')
bpy.ops.cm.save_project()
```

Do not block Blender's main thread with sleep/poll loops. Let its timers update and make later bridge calls. Preview first, inspect, then apply or use the UI's Cancel; do not bypass the active session by editing saved native state blobs.

## Delivery readiness and native actions

For separate body and detailed-head references, retain both imported meshes.
Fit and align their anatomical frames before combining explicitly selected
reference surfaces; exclude the body's placeholder face from the final skin
projection. Review the ears, rear skull, neck transition and digits in profile
as well as from the front. A successful topology check does not establish a
clean silhouette or complete texture coverage.

The native anatomy helpers offer explicit fallbacks when scan projection folds
an ear root or damages digits. These restore native anatomy, so review their
likeness against the source rather than treating them as exact scan recovery:

```python
from create_metahuman import native_feature_restore, restore_brush

# World-space centers measured on the aligned source, one per side.
native_feature_restore.restore_ear_patch(bpy.context, measured_ear_centers)
native_feature_restore.restore_extremity_anatomy(bpy.context, hands=True, feet=True)

# An inspected source outlier may need a larger correspondence search.
# Displacements remain capped at 0.5 mm per iteration.
session = restore_brush.RestoreSession(bpy.context, mode='SURFACE')
try:
    session.begin_stroke()
    session.polish_region(inspected_centers, radius=.06, iterations=60,
                          source_adherence=1., max_source_distance=.04)
    session.finish(True)
except BaseException:
    session.finish(False)
    raise
```

Refresh affected source skin, normal/cavity and expression-color maps after
accepting geometry repairs, then repeat the delivery checks below.

For a registered body scan whose frontal pose already matches, the same module
provides `fit_limb_depth(context, source_points)` and
`align_hand_axes(context, source_points)`. These retain native digit shapes while
measuring limb depth and finger direction from the scan. Inspect the profile;
frontal agreement alone cannot establish hand pose. Ambiguous source hand axes
and corrections outside the requested bounds are refused.

`skin_projection.repair` accepts an explicit `uv_origin` for a nonzero UV tile
(for example `(1, 0)` for a body atlas in tile 1002), plus an optional bounded
`max_distance`. Supply a verified miss mask and inspect distant correspondences
before enlarging that range. Ordinary callers retain the original local range.

```python
import bpy
from create_metahuman import guided, unreal_jobs

s, f = bpy.context.scene.cm_settings, bpy.context.scene.cm_features
print(guided.check_delivery(bpy.context, s, f))
print(unreal_jobs.running())
```

After resolving delivery problems, `bpy.ops.cm.export_bundle(push=True)` saves and exports the character through the ordinary delivery checks. Existing destinations are protected; use the revision/fresh-destination workflow rather than overwriting artist work.

Native rigging, texture requests and assembly retain requests/receipts. If observation times out or Blender reopens, inspect the existing action before issuing another one. A lost client connection is not proof that Unreal stopped working.

After connecting native facial review and applying controls, use `bpy.ops.cm.native_face_review(action='CAPTURE_VIEW')` to capture the currently framed Unreal level viewport at 1080p. Observe the original `cm_face_review.receipt`; its `shaded_capture` records the image path, applied controls and verified evaluated curves. Inspect that image before accepting a pose. Capture retains the current camera/playback and saves no native assets. Restore previous playback with the existing `RESTORE` action when finished. Use the matching rebuilt native bridge so poses evaluate even when the editor viewport is not ticking.

## Practical agent boundaries

An automatic head wrap can retry once after a `mesh_ops.FitValidationError`, using temporary conservative protection. Other exception types and already conservative/manual/full-body fits are not retried. A recovered result records JSON in `result['cm_wrap_recovery']` with `attempts`, `method`, `primary_error` and `review_required`; Auto Wrap receipts expose it as `fit_recovery` after successful completion. Inspect likeness and difficult regions before accepting it. The guard checks newly collapsed triangles, not all intersections or pre-existing template defects.

In an interactive Blender session, ordinary Wrap stages numerical fitting in an owned Blender worker. Observe `auto_wrap_jobs.running()` and `auto_wrap_jobs.fitting()`; use `auto_wrap_jobs.cancel()` for either detection or fitting. Completed detection points stay available after fit cancellation. Receipts include `detection_worker_pid` and `fit_worker_pid`; a successful operator return while the worker runs is not fit completion. Changed geometry, settings or landmark positions refuse publication. Final mesh/attachment publication still runs on the main thread; a retained production head can pause there for several seconds. Background Python operators remain synchronous unless `auto_wrap_jobs.start_fit(context, guided=...)` is explicitly used.

`bpy.ops.cm.save_project()` checks destination space before image packing and file writes. `resource_budget.project_save_storage(scene)` estimates the whole-file carrier and external-image packing allowance; it is not a disk reservation. Resume the resulting `project.blend` with `bpy.ops.cm.project_file(filepath=..., part='RESUME')` only after saving the current work. Retain the project directory and check missing-image warnings; a saved scene can still contain unavailable external textures.

Use `bpy.ops.cm.save_custom_body(filepath=...)` for an accepted body after finishing edits. Keep the OBJ and `.cm-body.json` companion together for anatomical state. It rejects a head-only result and checks destination space before staging. Failure during publication restores old outputs; if that restoration fails, retain the named recovery directory. Import from Project remains the route for part maps and retained sculpt layers. A successful OBJ round trip does not certify neck color, expression deformation or Unreal appearance.

Native view receipts include `shaded_capture.skin_expression_state`: supported head material path, evaluated `values`, `active_count`, `driver_count` and `animated_textures`. Compare these inputs between neutral and expressions on the same material. An `available=False` record means the diagnostic is unsupported, not a neutral result. Active inputs do not prove visible wrinkles or color changes; inspect correctly exposed images and retain any failed capture receipt separately from a later successful one.

`shaded_capture.camera_state` records the piloted camera, exact-view flag, post-process blend weight and exposure settings/override flags. A free viewport or unsupported camera reports `available=False` without failing the image capture. Camera inputs exclude volume and viewport exposure overrides. Keep the same framing/exposure and return to neutral after expressions before attributing initial softness to texture content.

Use the normal export/texture-refresh path for full WM/CM maps. It invokes `skin_bake_layers.native_wrinkle_baseline` when needed, then `unreal_native_animated.prepare` to bind conversion to a verified neutral normal/albedo and source hashes. Do not pick a convenient reference normal independently: retained skin edits can make its basis differ from the full maps' authored neutral. Add-on CM outputs are full color maps; native numeric deltas need explicit DELTA encoding. A successful six-map bake/encoding check is separate from native animated material appearance acceptance.

Detail and retained-wrinkle update requests include `storage_budget` estimates. Low-space refusal occurs before creating their job folders or setting wrinkle pending markers. `resource_budget.scene_snapshot_storage(scene)` is a cheap scene-carrier estimate without mesh evaluation or pixel readback; it is not a disk reservation or a bake budget. On a preparation/launch exception, inspect the original job state rather than creating duplicate requests: pre-launch carriers are cleaned, while a live worker's inputs remain protected until exit.

Set `bpy.context.scene.cm_groom.simulation_policy` before the normal groom `PUSH`: `SOURCE` (default), `STATIC`, `RODS` or `SPRINGS`. The request snapshots the policy; changing the next-Push UI does not change an in-flight request. `SOURCE` retains captured group physics and LOD flags. Explicit modes affect all groups/LODs on the new revision only; other force/constraint settings remain captured. Native receipts include `simulation_policy` and per-group `simulation` authored flags. These describe configuration, not observed Niagara motion or collision acceptance. Review the actual character before accepting physics.

With the current rebuilt bridge, `CreateMHGroomLibrary.capture_groom_representation_state(component)` also includes `runtime_simulation`: live Niagara system paths, registered/active/paused flags, controller availability, execution state and elapsed simulation age. Compare two captures during normal playback to detect an advancing solver; desired age and asset enable flags alone are insufficient. The inspector waits for pending native work without stepping time or changing simulation settings. Controller advancement does not verify GPU particle positions, collisions or finished hairstyle quality. Normal shaded native view receipts include these diagnostics in `rendered_grooms`.

Check runtime physics in normal Unreal Simulate/Play mode. The still editor world can retain zero-age controllers even when the same groom advances normally in simulation. Treat that result as inconclusive for runtime delivery. Read-only runtime component inspection is separate from the add-on's editor-world replacement and restore actions; stop simulation before those editor mutations. Component simulation overrides and project scalability can also affect the final behavior.

For a local surface repair, `PaintSession.stamp_surface(world_point, polygon_index, erase=False)` uses the session's world-space geometry and base polygon indices. Call `begin()` before one or more stamps and `end()` after the stroke, then inspect `publish()` before applying. The footprint crosses connected triangle edges within the brush sphere, including UV seams, without jumping to disconnected nearby surfaces or unrelated atlas islands. Radius uses local texel density; this is a spherical surface selection, not an exact geodesic brush. Shared atlas texels cannot be edited independently. The older `stamp(uv)` remains an explicit atlas-space operation. Use normal session Undo/Redo and `finish(False)` to discard a proposal.

Groom Keep supports inherited Blueprint SCS components with the current source bridge. Preview records `blueprint_inherited`; Keep can create a child-only override and reports `blueprint_result.local_override_created`. Restore removes that review-owned override so later parent changes continue to inherit, or restores the preceding state of an existing local override. The durable `blueprint_override_token` must match component metadata before deletion. Do not fabricate ownership markers or bypass a conflict: use Close Review / Retain Current Edits when later artist ownership or properties changed. Parent Blueprint files join the source guards for inherited reviews.

Owned child removal also checks `blueprint_template_after`, a native snapshot of persistent editable settings and owned subobjects outside the controlled groom fields. A changed transform or other authored setting refuses deletion. `CreateMHGroomLibrary.snapshot_groom_template(component, archetype=False)` supplies this read-only snapshot; self paths are normalized across template ownership/reloading. External asset references remain paths, not deep graph snapshots. Do not rewrite snapshots to force a restore over an artist edit.

Reconnect a missing review link with `bpy.ops.cm.recover_groom_review(filepath='/path/to/review/preview.json')`. It validates the record/project and updates Blender's review link without dispatching an Unreal action or changing the last Push result. `groom_jobs.find_replacement_reviews(bpy.context)` lists locally saved candidates for the normal picker. Recovery refuses finished/foreign reviews and replacement of an unresolved current review; it observes an older pending exchange rather than resubmitting it. Open the recorded Unreal level before invoking the normal Keep/Restore actions. New receipts retain the exact Unreal project; those actions target that project rather than a possibly different scene selector.

Smart Paint also accepts an explicit atlas mask through `PaintSession.apply_mask(weights, expected_uv=uv_signature)`. Use finite 0–1 weights with the same dimensions and lower-left image origin as Blender pixel buffers. Supply the current UV signature from `skin_projection.uv_layout_signature(obj)`; a changed layout is refused. The mask becomes one stroke using the session's selected reference/correction settings, so normal stroke undo/redo, publishing and Apply/Cancel remain available. This does not decide which skin needs repair or infer a replacement texture. Finish with `session.finish(False)` to discard a candidate, or review it before accepting.

With LookDev enabled, set `scene.cm_features.lookdev_inspection` to `DIFFUSE_COLOR`, `SHAPE`, `NORMAL` or `COMBINED` for albedo, geometry, shaded-normal or beauty inspection. This updates 3D viewports without changing material graphs, maps or geometry. Return to `COMBINED` when finished; background studio previews require Beauty. A color-only artifact is not evidence that the mesh needs smoothing. Compare the same framing across modes and confirm the result in Unreal before declaring a native skin defect fixed.

For photo sources, add supporting views with `bpy.ops.cm.add_supporting_photo(filepath=..., generated=True)` when they were generated. `bpy.ops.cm.refine_photo_views()` starts the asynchronous shape proposal; monitor `cm_features.photo_fit_status`, then use `bpy.ops.cm.apply_photo_fit()` only when ready. Applying retains the wrapped/native character, supporting images, current feature controls, body-placement record and paired wrap anchors. Inspect the new source before **Update Face**, color projection and native redelivery. A changed photo, calibration, trust flag, model or geometry invalidates the pending proposal. Generated references are inferred evidence and have lower weight than photographs.

- Operate on explicit source/template/result roles; preserve artist originals and accepted paint.
- Use supported regional tools and protect unrelated anatomy. Record what changed when making a substantial solver adjustment.
- Choose an invention budget with the character's design requirements. Protect identifying marks before a generative pass.
- Treat geometry, UVs and map provenance as linked. Resolve stale maps through the normal update path; explicit adoption of custom maps is an authoring decision.
- Inspect actual geometry and images, not only a successful return code. Report defects and uncertainty at the scope you checked.
- Save project state and use cancellation/recovery paths instead of launching duplicate workers or creating many experimental copies.
- Groom clearance uses `bpy.ops.cm.groom(action='SOLVE_CLEARANCE')`, followed by `APPLY_CLEARANCE`, `REVERT_CLEARANCE`, `RESUME_CLEARANCE` or `CANCEL_CLEARANCE`. Configure `scene.cm_groom.clearance_head`, `clearance_region` and the physical limits first. Poll `groom_clearance.running()` / `ready()` and inspect `scene.cm_groom.clearance_report`. Applying unresolved proposals requires setting `clearance_accept_partial` for that proposal after review. Collision counts do not establish artistic or animated acceptance; inspect native front/profile/back views and preserve the original groom when placement gets worse.
- For ear tucking, set `clearance_region='EARS'`, `clearance_route='TUCK_EARS'` and `clearance_back_axis` in the collider's local frame (standard native heads: `(0, 1, 0)`). Nearest-surface mode remains `SURFACE`. Compare sampled whole-head contacts as well as the ear view; the surrounding guard prioritizes avoiding worsened contacts, so an infeasible strand can keep its original shape. Older saved nearest-surface proposals retain default routing settings when resumed.
- After Push, select the existing character actor in Unreal and call `bpy.ops.cm.groom(action='PREVIEW_REPLACE')`. `replacement_component` overrides the default component name from `wardrobe_slot`. Poll `groom_jobs.running()` / `poll()` and inspect `exchange_result`. Review the actual character, then call `KEEP_REPLACE` to save its blueprint or `RESTORE_REPLACE` to restore the preceding actor and any blueprint change made by this review. `replacement_origin` retains the recovery folder. `CLOSE_REPLACE` closes tracking without overwriting current artist edits. It does not save the level or undo a saved blueprint. `APPLY_ACTOR` is the separate-component layering action and should not be used to replace existing hair.
- Inspect Push receipt fields `representations` and `strand_lod_fallbacks`. Fresh captures can retain same-project imported card/mesh geometry for fully compared, matching strand groups. For position-only edits, `scene.cm_groom.fit_lod_meshes` enables private mesh fitting through the configured numerical worker. Rows with `deformed=True` list `private_meshes`; inspect their candidate fit receipts and rejected LODs. The worker's motion-retention metric measures agreement with its proposed deformation, not likeness. Changed attributes/layout, unavailable origins and unsupported procedural recipes retain fallback. Rebuild the current bridge. Atlases remain shared native dependencies, not portable content embedded in strand JSON.
- Native `CreateMHGroomLibrary.capture_groom_representation_state(component)` reads renderer-selected `geometry`, `selected_lod` and `lod_visible` per group; `requested_lod` is separate. Current shaded face captures include these records as `rendered_grooms`. Inspect the image too: valid geometry selection is not proof of acceptable hair shape or lighting. A Creator-rest binding may require a private assembled-face binding; replacement receipts record `binding_retarget` and `owned_bindings`. Retain those assets and the review folder for recovery rather than deleting them after Keep.
- Fresh native captures also retain independent `group_sources` ancestry. Inspect replacement receipt `group_controls` and, after Keep, `blueprint_group_controls`; component width/shadow/other controls follow source groups rather than their new indices. Set `scene.cm_groom.replacement_group_defaults=True` before a new preview only when incoming asset settings are intended. The stored review policy owns Keep even if this next-preview control later changes. Ambiguous unequal controls require that explicit choice; legacy captures without ancestry retain ordered compatibility.

For operator definitions, begin with [guided workflow](../create_metahuman/guided.py), [native body jobs](../create_metahuman/native_body.py), [Unreal jobs](../create_metahuman/unreal_jobs.py) and [native groom review](../create_metahuman/unreal_groom_revision.py). These are Python interfaces, not a promise that every experimental helper has a polished artist workflow.

For supplied body textures, keep `cm_features.body_texture_policy='SOURCE'` unless the artist requests native clothing layers. This disables Creator's default top/underwear masks while retaining clothing already painted into the source atlas. For a separately sourced head, verify the physical shared boundary before editing geometry. `skin_join.reference(context, return_mask=True)` prepares a body-atlas-guided head collar reference and a protected face/ear mask for Smart Paint. Inspect it before applying. `skin_join.clear_collar_projection(context, mask)` is an explicit cleanup for false bust-cut edges in head normal/cavity maps; it attenuates collar detail, so use it only where that detail is invalid. Retain map provenance and inspect front/profile/back after updating the existing native Character. Both operations preserve body maps and mesh positions.

For separate detailed-head and body meshes, head scale alignment alone does not establish a correct join. After reviewing placement, use `body_surface_join.fit(context, body_source, neck_top=..., torso_bottom=..., torso_half_width=...)` with an upright aligned full-body reference and explicit collar bounds. It solves head and torso together against the actual source triangles, treating UV duplicates and the shared 92-point boundary as coupled physical vertices. It preserves the anterior face and limbs, rejects guarded seams or core surface residuals above 2 mm, and reports the measured core error separately from the blended boundary. Review source/result at identical framing from front/profile/back. Repeat calls replace its own shape keys; failed calls retain the preceding accepted keys. Confirm material nodes read the latest authored maps; stale packed previews can otherwise mislead both color repair and visual checks.

For a frontal eye reference, `photo_lid_contour.solve(data, observations)` transports independently observed upper/lower contours and corner tilt onto the native aperture. Prepare native anatomy with `eye_fit_jobs.prepare`; run the numerical module in the configured inference Python. Observations use pixel landmarks, iris spacing, and sixteen ordered points per eye for both reference and current render. The fit normalizes against iris spacing, retains globe placement, and limits local movement to 3.5 mm. Validate the proposed head triangles before publishing and compare the actual neutral render and expressions afterward. Follow the person's reference rather than demographic presets.

`photo_feature_texture.lips` and `eyelids` prepare local photo color proposals for Smart Paint. Supply the actual frontal review camera parameters in world meters. Eyelid observations are image-left/right; native skin weights are sorted by their spatial support. Sclera/iris pixels are excluded from skin continuation. `paint_heal.heal_uv` prepares a masked color repair using donors from the same UV island, excluding atlas background. These return proposals; apply through `PaintSession`, retain authored map provenance, rebuild affected color animation maps, and refresh the existing native asset. Inspect blink appearance independently: color repair is not a certificate of animated lid geometry.

For native material comparisons, retain repeated unchanged screenshots as a rendering-noise control. A successful Shaded Capture and zero expression drivers do not prove neutral appearance equality. Check `shaded_capture.render_warmup` for active/released viewport overrides, then compare A/B changes against unchanged-baseline variation. Use the final renderer when the viewport baseline is unstable.
For photo eye matching, compare the reference and a frontal neutral render with independent image landmarks using `photo_eye_core.iris_guidance` and `compare_iris_observations`. Inspect each eye's observed color, aperture and iris-to-eye width. Palette parameter readback is insufficient for assembled characters with baked iris textures: update Creator eyes, reassemble the existing Blueprint, and review the rendered result. Keep lighting and framing fixed for before/after comparisons; image-space color differences are not recovered albedo or an overall likeness score.

Use `photo_fit_core.review_rendered_landmarks` for a delivered face, passing independent 478-point pixel detections for the reference and frontal neutral render. It reports regional error after iris-center translation/scale alignment, without rotating or warping the images. Preserve the images with the report and judge the actual likeness; source-solver error reductions alone do not establish that the final native character improved.

For standard assembled optical eyes, `unreal_eye_bake.stage` and `publish` provide a native scripting path for iris color changes without full assembly. Stage on a face component, render the staged iris textures through its existing baked eye shader, then publish the reviewed pair to the linked Character and Blueprint. Keep cornea size and pupil dilation unchanged for this path. Save artist edits first; changed shaders, parameters, bindings or staged pixels reject publication. Retain the publication receipt and old textures. A successful stage is not a visual acceptance or a completed publication. See the [eye workflow](workflows.md) for scope and recovery limits.


For neutral gaze correction, use `native_feature_restore.align_neutral_gaze(context)`. It transports the native anatomy's UV optical offsets into the fitted head frame while retaining fitted globe centers and radii. Do not force UV iris-pole axes onto a common forward vector: those poles are not the calibrated visual axes. Preserve iris/cornea appearance unless separately requested. Publish through the existing Character, refresh its rig and assembly, then judge the actual frontal render and expression movement; numeric optical-axis agreement alone does not establish gaze quality.




An existing Character geometry request may set `update_textures: false` to preserve skin settings and skip redundant texture encoding/import during a shape-only Creator review. Save the Character and release a script-owned editing state before opening its asset editor; an already registered scripting editing state prevents Creator from opening. Preserve a live UI-owned editing session during edits.

For a local facial-profile correction, `source_profile_fit.fit` measures frontal depth against an aligned source mesh inside an explicit per-vertex mask. It excludes hidden native vertices, retains X/Z coordinates, bounds depth movement, and reports source error. Apply its proposal through the surface guard and verify unchanged protected vertices. Keep eyes, lips and unrelated facial regions protected unless their correction is requested.

Review facial repairs in the live Blender add-on before sending geometry to Unreal. Use Blender MCP to operate the add-on and compare the original reference with the evaluated fitted head and its actual eyeballs under matched views and lighting. Inspect front, profile, back and an oblique close-up of repaired features; inspect basic expressions when available. Check upper-lid hood shape, lid/globe intersections and surface folds independently of numerical source distance. A successful solver receipt is not visual acceptance. Keep visibly defective candidates in Blender, preserve unrelated regions and the original input, and do not export, rig or assemble them as finished results. After Blender acceptance, review the same existing Character in MetaHuman Creator before rigging or assembly.

For local source-skin reprojection, `skin_projection.repair` accepts explicit `source_face_mask` and `target_face_mask` boolean arrays, one per evaluated triangle returned by `surface`. Exclude source eyeballs from eyelid skin donors and select the matching target skin charts before transferring color; nearby surfaces and stacked UV charts are not interchangeable. Build a feathered anatomical mask, inspect a proposal, and apply through Smart Paint. Reproject normal/cavity detail against the accepted geometry separately; color repair alone does not fix a stale crease in a normal map. Preserve pixels outside the repair mask and update affected expression-color baselines. Original source resolution and destination atlas resolution must be reported separately.

`RestoreSession(..., target_object=f.body_result, source_object=reference)` repairs the accepted body using its own template. In the interactive Repair Surface operator, selecting the accepted body chooses that target. Return head expressions to Neutral first. `polish_region` accepts canonical `vertex_weights` in [0,1]; the minimum weight across UV copies controls their shared physical vertex. `preserve_anatomy=True` smooths displacement relative to the aligned template, retaining local anatomical volume instead of shrinking the surface. Keep the shared neck ring, face and unaffected limbs locked. Inspect the complete shoulder/arm junction from front, profile and back: projecting only the back-facing half can create a discontinuity around the arm.

For upright references in meters, `limb_sections.lateral_offsets` measures lateral X/Y limb offsets from explicit horizontal source/target sections. The caller supplies increasing heights, lateral-strip width, maximum movement and the anatomical transport mask; it does not automatically classify limbs or certify a fit. Use source section placement before nearest-surface projection when an arm is close enough to the torso to choose the wrong donor surface. Apply through the normal triangle guard, verify protected coordinates and neck continuity, then inspect shaded appearance. Handle the body's offset UV tile explicitly when rasterizing regional masks. Source albedo can contain baked underarm shadows; chart-aware Smart Paint healing is a separate, localized color repair.

After a body geometry update, distinguish the editable Creator asset from its previously assembled Blueprint. A body DNA audit alone does not establish that a game-ready mesh contains the repair. Assembly now compares the current Creator LOD0 render surface against the output Body mesh. Require complete coverage without clothing; native clothing builds may remove covered vertices, so verify all remaining output positions and report missing coverage separately. This does not certify that a clothing mask is correct: visually inspect exposed skin, cuffs and neckline. Retain the geometry receipt and review the actual assembled actor. Body witnesses are supported by `native_geometry_state.capture`; include the `body` role for full-body transfers, and require its native geometry audit before adopting that witness. Review a native body motion with face copy-pose and body/face post-processing enabled. A stock Body component can legitimately have no locomotion AnimClass when driven by Sequencer; never assign a face control clip as body animation or replace artist locomotion merely to populate that field.
### Generative skin layers

The Skin workspace can attach local bruises, cuts, scars, blemishes, freckles and grain to the fitted head. Layers retain their mesh coordinates and blend over the accepted face maps. Keep the scene in Neutral when staging or applying.

```python
from create_metahuman import skin_layers

# XYZ coordinates in Blender scene units. Pick them on the fitted face.
bruise = skin_layers.create(bpy.context, 'BRUISE', [cheek_xyz],
                           label='Cheek bruise', radius_mm=16,
                           strength=.55, invention=.60, seed=214)
folder, process = skin_layers.stage(bpy.context)
# Observe process / receipt.json, then preview or apply the current candidate.
skin_layers.preview(bpy.context)
skin_layers.apply(bpy.context)
```

Use `operation='ENHANCE'` and a low invention budget for an existing mark. Pass several ordered surface points for a scar or cut. Change the layer controls and bake again to revise only that layer over the same base. The panel accepts a retained Smart Paint mask or a matching UV albedo guide. The built-in generator uses a seeded surface-space material model. Use the existing texture update workflow to deliver the applied face maps to an already linked Unreal character.

Choose `generator='DEPTH'` with an optional `brief` to add a learned color proposal to a layer. Set `scene.cm_skin_depth_base` and `scene.cm_skin_depth_control` to the local Diffusers SD 1.5 and depth ControlNet directories, and set `scene.cm_features.skin_solver_sr_python` to a CUDA Python environment with Diffusers, Transformers, Accelerate and the existing image-worker dependencies. Provision the pinned models with `python tools/provision_optional.py skin-depth-base --download` and `python tools/provision_optional.py skin-depth --download`. The model sees two masked, depth-conditioned views of the fitted character. The bake projects the color residual back into visible skin and keeps the layer's procedural normals, roughness, and cavity response. Each model draft and its conditioning images are available beside the bake receipt.
