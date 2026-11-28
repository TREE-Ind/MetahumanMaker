# Reference-priority face refinement

The photo fit can now refine a bounded starting identity using facial proportions,
multiple views, an optional source-mesh depth prior, and a visible bald scalp.
These controls improve the reusable photo workflow; they contain no character-specific
coordinates or presets.

1. Fit the primary front portrait and inspect its overlay.
2. Add neutral supporting photographs. Mark generated supporting views as generated;
   they are inferred observations and receive one quarter of a real view's weight.
3. Enable **Refine Facial Proportions**. For an unobscured bald scalp against a clean light
   background, also enable the scalp outline option. Leave it off for hair or headwear.
4. Optionally select an aligned reference mesh for weak facial depth constraints.
5. Refine from the supporting views, then update the wrapped face. The photo path
   uses denser, balanced nose, jaw, brow, eyelid, and mouth anchors during wrapping.
   A spectral condition bound stabilizes the dense interpolation, and the initial
   displacement is checked for triangle distortion and new surface intersections
   before it becomes the projection baseline.
6. Inspect the front, both profiles, back, and basic expressions before delivery.
   Reproject photo color after accepting geometry changes.

The solver combines robust landmark reprojection, nine eye-span-normalized facial
measurements, centered eye contours, optional directional scalp supports, and a weak
mesh depth prior. Bounded identity and camera updates retain the existing model's
eye and dental identity. Acceptance checks reject regressions beyond regional and
proportion tolerances; rejected candidates retain the starting fit. Reports expose
the before/after measurements and whether refinement was accepted.

The supporting-view cameras and measurements estimate shape from images. Generated
profiles cannot establish unseen anatomy. A lower fitting error is useful evidence,
but it does not establish a perfect likeness or a benchmark against other solvers.
The fit report measures the model before wrapping. Independently inspect the final
native render: wrapping, perspective, lighting, and landmark detection can change
its apparent proportions. `photo_fit_core.review_rendered_landmarks` provides a
separate frontal photo/render diagnostic without deforming either image.

Native gaze restoration separately measures each spherical eye's optical axis from
its compatible iris UV layout and rotates it around its own fitted center. It
rejects unsupported layouts instead of applying a guessed common head rotation.

Photo tone matching calibrates a regular native body's exposed hand skin separately
from the head atlas. Surface tone continuation carries that calibration across UV
seams while preserving bounded local texture variation.
# Local lips and neck refinement

`native_feature_restore.restore_lip_contour(context, reference)` restores the mouth from a retained, compatible head using native lip joint weights and compact spatial support. It keeps the surrounding accepted head and separate eye objects. The correction is an adjustable shape key; `maximum_mm` limits its displacement.

`native_feature_restore.fit_neck_silhouette(context, camera, contour)` accepts ordered normalized `(y, left, right)` silhouette observations in a calibrated photo camera. It measures mesh cross-sections, fits bounded widths, and pins the head/body attachment ring. Its optional depth and submental adjustments are explicitly inferred artistic refinements, not recovered frontal-photo depth. Both functions validate the surface and retain the previous correction if preparation fails.

Photo color projection includes confidently segmented neck skin connected to the face, and facial feature alignment fades to identity below the chin. Clothing and background remain outside the projection mask. Reproject albedo after geometry changes, regenerate expression color maps from that accepted albedo, then update the existing native Character, rig and assembly.
