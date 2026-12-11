# Body pose models for camera teleoperation: research (2026-11-09)

The task: estimate a person's 3D pose from one camera, live and without shaking, and map it to the G1 so a person can drive the robot safely in simulation and later on the real robot.

This page reviews five models, the pre- and post-processing their authors describe, and the datasets we could use to compare model and processing combinations. It ends with an experiment plan.

How it was made:

* Eleven research agents read the primary sources (model cards, code, papers, licence files, issue trackers).
* Eight independent fact-checkers re-opened the sources for the five models, the alternative models and the two dataset surveys, and tried to refute the findings.
* Four reviewers then checked this page: two against the research notes, one re-verifying 18 key claims on the web (all 18 held), one testing the reasoning and the plan.
* The surveys behind sections 3 and 6 (pre-processing, post-processing, robot side) had no dedicated fact-check. The web check confirmed their main figures; treat the rest as single-source.

Nothing was run, no weights were downloaded and no licence or gated-model terms were accepted. Every speed quoted for this laptop is an estimate until we measure it.

**Measured since (2026-11-10):** [pose-benchmark.md](pose-benchmark.md) tests NLF, InstantHMR and MediaPipe with our processing on CMU Panoptic video with 3D ground truth, on this laptop. It recommends NLF-L (joints only, detector once a second), an edge freeze and a One-Euro filter instead of the deployed stabiliser.

Terms used on this page:

* **Joint error** is the mean distance between predicted and true joints with only the pelvis aligned (MPJPE in the papers).
* **Error after alignment** is the same after the best rigid rotation and scale are removed (PA-MPJPE). It hides the depth and rotation errors we care about, so it flatters every model.
* **Causal** means using only the current and past frames, so no look-ahead delay.
* **MHR** is Meta's open body rig. **SMPL** is the older standard body model that robot controllers expect; its files are non-commercial.

## Bottom line

* **None of the five models is temporally stable by itself.** Sapiens2, InstantHMR, Fast SAM 3D Body and SAM 3D Body estimate each frame on its own. MocapAnything uses time, but only offline, with future frames. Stability has to come from the processing around the model and from the robot side.
* **First to test for the live loop: InstantHMR, with NLF-L beside it.**
  * InstantHMR is the cheapest to try. On its published desktop figures (about 5 ms per person on an RTX 4070) it should fit the speed budget here, its README lists Windows, it ships as ONNX and it outputs joint angles. None of that is measured on this laptop.
  * NLF-L (outside the list, section 2) is the stronger candidate on published evidence: about 9 mm more accurate after alignment, one uncertainty value per joint, and 16 ms for its core model on the same RTX 4070. Its setup cost is higher.
  * Nothing shows that either reads an arm reaching towards the camera better than MediaPipe does. InstantHMR is three days old, its raw shake is ordinary and wrists are its worst joint. The accurate weights of both are non-commercial.
* **Most accurate of the five: SAM 3D Body and its fast variant.** Fast SAM 3D Body has already driven a Unitree G1 from a camera. Both are likely too slow on this laptop to be the main tracker, and the Fast SAM 3D Body authors added a second camera because self-occlusion from one viewpoint made the robot jitter during large body rotations. Best role: pose reference on recordings (depth only once checked against a side camera).
* **Sapiens2 is a 2D model.** It gives no depth, so it cannot fix our problem alone. Useful as a high-quality 2D reference on recordings.
* **MocapAnything does not fit.** It is an offline animation tool for arbitrary character rigs.
* **Other models outside the list.** RTMW3D is a cheap extra that runs on Windows as it is. The GEM-SMPL webcam demo is the one direct test of a learned motion model with a causal live-webcam path; it is optional because its setup is the riskiest. GEM-X waits until it handles half-body views.
* **Processing matters as much as the model.** Cheapest first: a calibrated camera, a steady crop box, frozen bone lengths, a per-frame fit to 2D keypoints with temporal terms, a hand-size depth cue (our own idea, untested), a validity gate that freezes the robot, and a light filter on joint angles. More low-pass filtering will not fix depth that is wrong for several frames. No source shows any of these steps fixing that failure, so each is a hypothesis for the experiment.
* **Safety.** All four human-pose models are fine to try in MuJoCo. None should drive the real robot without the gate and the robot-side limits in section 6, which are not optional.
* **No public dataset matches our setup** (frontal webcam at 1–2.5 m, cropped at the waist, arms reaching towards the lens). Our own recorded benchmark with side cameras decides. Public sets cover general accuracy, shake, hands and the robot side.

## 1. The five models

| Model | Output | Uses time? | Published speed | Licence | Verdict for this task |
|---|---|---|---|---|---|
| **InstantHMR** (NaturalPad, Nov 2026) | Joint angles on Meta's MHR body rig, 70 3D keypoints, camera-frame position in metres | No. Causal filters in the demo | Model only: 1 ms per person with TensorRT, 4.4 ms with ONNX Runtime. Whole stage with the fit: 4.7–5.7 ms with ONNX Runtime. Desktop RTX 4070. Default detector about 27 ms, run on every frame | Code Apache-2.0. Accurate weights non-commercial | **Test first,** with NLF-L (section 2) |
| **Fast SAM 3D Body** (USC, Mar 2026) | MHR rig as in SAM 3D Body (next row), plus a conversion to SMPL for robot controllers | No. Small smoother added for the robot | 6–8 fps end to end on an RTX 6000 Ada. "About 65 ms" on an RTX 5090 | MIT wrapper on Meta's SAM License code and gated weights | Usable with work. Comparison point on recordings |
| **SAM 3D Body** (Meta, Nov 2025) | MHR rig: 70 3D keypoints, 127 joint rotations, mesh, hands, metres | No | Not published. About 1 fps stock; about 100 ms stripped down on an RTX 4080 Super (third party) | SAM License. Official weights gated; ungated copies under the same licence exist | Usable with work. Offline pose reference |
| **Sapiens2 pose 1B** (Meta, Apr 2026) | 308 2D keypoints with scores. **No 3D** | No | Not published. Third party: 76 ms backbone only on an RTX 5090 | Custom Sapiens2 License, not gated | 2D front end or offline 2D reference only |
| **MocapAnything V2** (Huawei, Apr 2026) | Joint rotations for a user-supplied character rig, as a BVH file | Yes, offline only | About 2.4 frames per second (120 frames in about 50 s) | MIT code and weights | Not suitable |

### InstantHMR

Links: [weights](https://huggingface.co/momolesang/InstantHMR), [code](https://github.com/Naturalpad-studio/InstantHMR), [paper](https://arxiv.org/abs/2611.09195).

* **What it is.** A family of small networks (20–32 M parameters) that take a 288 px crop of the person and output joint angles for MHR, Meta's open body rig. A second small graph turns those into 70 3D keypoints and a mesh. Built for phones, shipped as ONNX. The Hugging Face account is the first author's, and the official code points to it, so these are the official weights.
* **Why it is the first candidate.**
  * Speed: on the published figures the model stage is far inside our budget, so there is room for our own stabilisation on top. The default detector is the slow part (about 27 ms), and with one operator it can run rarely. The 1 ms figure needs TensorRT, which is undocumented on Windows, so plan on the ONNX Runtime figures.
  * Fit to this PC: ONNX Runtime with Windows named as supported, though nobody has reported running it on Windows or an RTX 50-series card. It needs a new Python 3.11 or 3.12 environment, because the pinned ONNX Runtime does not install on the Python 3.10 we use. PyTorch is only needed by its person detector. If PyTorch is installed for that, it must be the CUDA 12.8 build, to match the pinned ONNX Runtime; the README's install line uses an older build that does not support this GPU. To skip PyTorch, call the model with our own box; the demo pipeline class always loads the detector.
  * Output: joint angles on a jointed skeleton, with the arm landmarks we need (shoulder tip, elbow tip, inner elbow, wrist). Bone lengths are re-estimated every frame unless we freeze them.
  * It takes the camera's real focal length.
  * Version 1.1 (2026-11-08) adds a fit step that pulls the 3D pose onto the network's own 2D keypoints, which the authors say are about twice as accurate as its projected 3D pose.
* **What is not shown.**
  * Stability: the paper reports no temporal numbers. Result files in the repository's history show ordinary per-frame jitter (acceleration error about 22–25 mm/frame² unfiltered, which is 20–23 m/s² at 30 fps), and the authors' own attempt to feed back the previous pose barely reduced it.
  * Depth for arms reaching towards the camera: nothing published. The fit step only uses 2D, so it cannot tell whether a forearm points towards or away from the camera.
  * Wrists are its worst arm joint (about 70 mm error after alignment on EMDB, against about 38 mm for shoulders). It has no hand branch, so WiLoR stays.
  * No per-joint confidence. The only score is the detector's, and it goes stale between detector runs.
  * Waist-cropped people are untested, and 12 of the 30 keypoints its fit uses are on the lower body.
* **Accuracy.** The network alone is about 8–10 mm behind SAM 3D Body and NLF-L on the EMDB benchmark in the authors' own comparison: 48.8 mm against 40.3 and 39.3 after alignment, and 74.9 against 65.1 and 67.7 joint error. With the version 1.1 fit, the README lists 45.2 mm (one crop) and 44.4 mm (two crops, the default) after alignment. Those two figures are not in the paper.
* **Licence.** The accurate weights (nano to medium) are for non-commercial use. A commercially usable variant exists but is much weaker (72 mm against 49 mm). The licence text changed during release week.
* **Maturity.** Version 1.0 is from 2026-11-06. One committer, preprint only, no independent replication.

### Fast SAM 3D Body

Links: [project page](https://yangtiming.github.io/Fast-SAM-3D-Body-Page/), [code](https://github.com/yangtiming/Fast-SAM-3D-Body), [paper](https://arxiv.org/abs/2603.15603).

* **What it is.** SAM 3D Body made faster without retraining: a lighter person detector, hand crops placed from wrist keypoints so body and hands go through the network in one batch, fewer decoder passes and a TensorRT backbone. It uses Meta's gated checkpoint unchanged. The shortcuts cost about 3–5 mm of joint error on 3DPW and EMDB (8 mm on one close-interaction set), and an open issue says the paper's headline figures could not be reproduced.
* **Why it matters.** It is the closest precedent to our goal: the authors teleoperate a Unitree G1 from an RGB camera, with open code. The camera is an Intel RealSense (factory intrinsics, motion sensor for gravity), and the official code has no webcam source. The result is the authors' own, without tracking or shake numbers and without independent replication. Their pipeline sends the pose to NVIDIA's SONIC whole-body controller rather than to an IK solver. That controller is a learned tracking policy that absorbs pose noise, which our IK path does not.
* **What the precedent actually shows.**
  * The paper's appendix says one camera's self-occlusion destabilised the estimate during body rotations and made the robot jitter, so the real deployment used two cameras.
  * The released publisher delays the pose by 140 ms on purpose to interpolate between frames, on top of inference time. Its smoother is built to output the pose from about two frames earlier (read from the code, not measured).
  * Hands are not teleoperated.
  * A user reports serious drift on video even with the field-of-view estimator switched off (open issue), so fixed intrinsics are not shown to cure it.
  * There is no confidence output. The publisher only pauses when it does not see exactly one person.
* **Speed on this laptop.** Unlikely to reach 15 fps. The InstantHMR authors measured it at 130–192 ms per person on a desktop RTX 4070, excluding detection. An unofficial fork reports about 15 fps body-only on an RTX 5090 laptop under Linux, with a reduced setting. Nobody has published a Windows or RTX 5080 laptop figure.
* **Setup cost.** The setup script pins PyTorch 2.5.1, which does not support this GPU. Scripts are Linux shell. The robot path needs SMPL body-model files (non-commercial) and the detector is AGPL. A real accuracy bug was fixed on 2026-09-29, so use the code from that date or later, not the older forks.
* **Role.** Body-only with fixed camera intrinsics, as a comparison point on recordings. For the offline reference itself, use the stock SAM 3D Body, which is more accurate. Using this model as a slow source (8–12 Hz) that corrects the depth of a faster tracker is an idea, not a finding: nothing shows its depth is right for arms reaching towards the camera. Build that only if the model comparison shows a clearly lower reach-direction error rate than the fast tracker's.

### SAM 3D Body

Links: [code](https://github.com/facebookresearch/sam-3d-body), [paper](https://arxiv.org/abs/2602.15989).

* **What it is.** Meta's single-image full-body model (CVPR 2026 oral). The best published single-image accuracy on benchmarks it was not trained on (EMDB 61.7 mm, RICH 53.7 mm joint error, from Meta's paper; NLF scores better on RICH but trained on it). These figures are not comparable with the after-alignment ones in the InstantHMR section (40.3 mm for this model on EMDB).
* **Relevant strengths.**
  * Truncated bodies: on Meta's own test set, with the lower body cut off, its joint error is 67 mm against 98 mm for the next model.
  * A "depth-ambiguous" category in the same table: 53 mm against 92–102 mm. That set is close to its training data, so read the margins with caution. Nothing is published specifically for arms reaching towards the camera.
  * One jointed skeleton with explicit bone-scale parameters, so bone lengths can be frozen per operator.
  * Accepts known camera intrinsics, a person box, a mask and 2D keypoint hints.
* **Blockers.**
  * No temporal handling at all. Body size and camera position change from frame to frame on video (open issue, unanswered).
  * No confidence output.
  * Stock speed is about 1 fps. Stripped to body-only with a light detector it reached about 100 ms on a desktop RTX 4080 Super and 170 ms on a small laptop GPU with TensorRT (third-party figures).
  * The repository has had no functional commits since December 2025.
  * The official weights need manual approval from Meta, with reported rejections. This is a smaller obstacle than it looks: the SAM License allows redistribution, and ungated copies under it exist on Hugging Face (for example Comfy-Org/sam-3d-body, in safetensors format). Never load an unofficial `.ckpt` file, which can run code when opened. A safetensors copy is safe to open but needs a small loader.
* **Worth knowing.** A smaller checkpoint (ViT-H, 512×384 crop) has near-identical benchmark accuracy and nobody has timed it. A third-party C++ port (SAM3DBody-cpp) already runs webcam to G1 in a MuJoCo viewer through the open GMR retargeter, with a causal 6 Hz low-pass filter. It is simulation only: its real-robot output is a stub. Its converted weights are labelled MIT but remain under Meta's SAM License.
* **Role.** Reference for pose on our recordings, and for depth only after its own arm depth has been checked against the side cameras, because nothing is published for arms reaching towards the lens. InstantHMR was trained on its dataset's annotations and Fast SAM 3D Body is the same network, so it is not a neutral judge between them. It cannot be the reference for shake, because it has no temporal consistency.

### Sapiens2 pose 1B

Links: [model card](https://huggingface.co/facebook/sapiens2-pose-1b), [code](https://github.com/facebookresearch/sapiens2), [paper](https://arxiv.org/abs/2604.21681).

* **What it is.** A very accurate 2D keypoint detector: 308 points including hands, shoulder tips and elbow landmarks, each with a score. It needs a person box and works at 1024×768.
* **Why it does not solve our problem.** It outputs no depth. A second stage would have to turn 2D into 3D, and the towards-or-away ambiguity of a foreshortened arm stays in that second stage. The maintainer says no temporal model is planned.
* **Speed.** Meta publishes none. From third-party figures, the 1B model would run at about 3.5–5 fps on this laptop at native resolution (estimate). Only the 0.4B model or a reduced resolution gets near real time, and only with TensorRT or compiled PyTorch, which the sources show on Linux only. Meta has not characterised the accuracy at reduced resolution, and third parties disagree.
* **How much better is its 2D?** On Meta's own test set, 80 against 70 (average precision) for RTMW-X, a much lighter model. An independent project (ExMR) found RTMW only slightly worse, mostly at the feet, which we do not use.
* **Its 3D sibling.** A separate Sapiens2 head predicts a 3D point per pixel. The maintainer confirms it is unstable from frame to frame on video.
* **Licence.** Not gated and not limited to non-commercial use, but it bans "biometric processing" and activities that risk death or bodily harm, a list that ends with "the operation of critical infrastructure or machinery" (Sapiens2 License). Whether "critical" also applies to "machinery", and whether teleoperating a real humanoid falls under the clause, needs a legal reading before real-robot use.
* **Role.** Offline: label recordings with high-quality 2D keypoints to check how well each 3D candidate reprojects. Keep only keypoints with a score above about 0.5 that lie inside the image; joints that are out of frame can come back with wild coordinates.

### MocapAnything V2

Links: [code](https://github.com/phongdaot/MocapAnything), [paper](https://arxiv.org/abs/2604.28130).

* **What it is.** The authors' release for a SIGGRAPH Asia 2026 paper (a re-implementation, not the code behind the paper's numbers). Given a video and a rigged character, it predicts that character's joint rotations. Made for animating animals and custom characters.
* **Why it does not fit.**
  * It processes a whole clip at once, and its temporal layers look at future frames as well as past ones.
  * It is trained only on synthetic renders (animals and Objaverse rigs, some of them humanoid). Human video is an advertised input, but there is no real-human training video and no human benchmark.
  * Its output has no real-world scale and no position.
  * It gives no confidence.
  * Its rotations are free 3-axis rotations per bone, which do not map onto the G1's limited hinge joints without the same IK and safety layer we already need.

## 2. Models outside the list worth testing

| Model | Why include it | Main cost |
|---|---|---|
| **NLF** ([code](https://github.com/isarandi/nlf)) | Single frame, with one uncertainty value per joint. Its authors measured a correlation of about 0.5 with the true joint error on 3DPW, and an independent paper calls it reasonably well calibrated. Close to SAM 3D Body accuracy (39.3 mm on EMDB after alignment). Core model 16 ms per person in PyTorch on a desktop RTX 4070 (11 ms after an ONNX export), timed by the InstantHMR authors. | Non-commercial weights. A user reports noisy depth and wrong poses lasting several frames for occluded arms on video, which is our exact failure. The paper that found its uncertainty well calibrated also reports odd outputs on truncated people and close-ups, which is our framing. The uncertainty has no documented scale, so we must tune the freeze threshold ourselves. Published speed covers the core model only; the shipped wrapper runs a heavy YOLOv8x detector (AGPL) every frame. Untested on RTX 50-series |
| **GEM-SMPL webcam demo** ([code](https://github.com/NVlabs/GENMO)) | The only released learned motion model found with a causal live-webcam path (it looks at the last 120 frames). CoMotion is also causal, but runs at about 6 fps on its reference GPU. This is the direct test of whether a learned motion model removes the multi-frame depth errors that filters cannot. | Highest setup risk: non-commercial, body only, 4 s warm-up, weights only reachable at an old revision (the demo's download is broken as shipped; no commits since June 2026), Linux-style setup, speed unpublished. Open issues say the released checkpoint does not reproduce parts of the paper. The live output is the newest frame of the window, a mode whose accuracy and shake are unpublished, and the default threaded pipeline lags by 5–10 frames |
| **RTMW3D** via [rtmlib](https://github.com/Tau-J/rtmlib) | Trivial to run here (ONNX Runtime), body and both hands as 3D keypoints with scores. A cheap second opinion. | Depth quality in the wild is unknown. Weights were trained on non-commercial data |
| **GEM-X** ([code](https://github.com/NVlabs/GEM-X)) | Per-frame body and hand models with licences stated as commercially usable, on current PyTorch (its motion-over-time model is offline only). Its body weights start from SAM 3D Body, so Meta's terms apply too. | Per-frame cost is two or three very large networks, speed unpublished. An open issue shows it failing on half-body views, which is our normal framing. The hand model is tuned for head-mounted views and its card lists Linux only |
| **MediaPipe** (current) | The control. | Known depth problem |

In the plan of section 5, NLF-L and RTMW3D are in the first comparison, the GEM-SMPL demo is optional and GEM-X waits.

Left out after review: PEAR (fast, but the released model is far larger than the paper's, and nothing shows its depth is stable), WHAM and GVHMR live (old Linux-only stacks or offline), CoMotion (about 6 fps on its reference GPU), FMPose3D and other 2D-to-3D lifters (lab-data depth, no wrist orientation or hands). GVHMR is still useful offline as a smooth reference.

## 3. Pre- and post-processing

### What the five projects describe

| Model | Before the network | After the network |
|---|---|---|
| **InstantHMR** | Person box from RF-DETR on every frame by default; optionally every N frames, with the box following the previous 2D keypoints in between. 1.2× square crop at 288 px. Conditioning on the real focal length. With the fit, a second, zoomed-in crop by default | Fit of the pose to its own 2D keypoints (one optimisation step inside the graph). One-Euro or alpha-beta filter on joint angles (claimed 35% or 27% less jitter for under half a frame of lag). Box tracking |
| **Fast SAM 3D Body** | YOLO pose detector for the box and wrists. Hand crops placed from the wrists. Crop size 384–512 px (256 px costs 3 mm, 128 px costs 28 mm). Known intrinsics, or a small MoGe-2 model to estimate them. Gravity direction from the camera's motion sensor | Hand result merged only if four checks pass. Fast conversion to SMPL. Five-frame learned smoother. Interpolation to 50 Hz with a 140 ms delay. Publish only when exactly one person is seen. A second camera |
| **SAM 3D Body** | Person detector. 1.25× padded crop at 512 px. Intrinsics from MoGe-2 or supplied. Optional mask. Optional 2D keypoint hints (two exact hints improve EMDB joint error from 63.3 to 58.9 mm; hints noisier than 5% of the box make it worse) | Hand and body fusion with four validity checks and a second, hinted body pass. Nothing temporal |
| **Sapiens2** | Person box, 1.25× padded 3:4 crop at 1024×768. Averaging with a mirrored copy (doubles the cost) | Sub-pixel decoding of heatmaps. A score threshold. Nothing temporal |
| **MocapAnything V2** | Background removal, crop to the subject, image features from DINOv2, a reference rig | None at inference |

Two patterns stand out. Every published 3D benchmark figure for SAM 3D Body and InstantHMR assumes the true camera intrinsics. And the two projects that target live use both add their own small causal filters, because the models have none.

### Recommended stack for our task

Ordered by cost. Steps 1–3 are nearly free and go in before any model comparison.

How much of this is proven: no source shows any of steps 4–8 fixing a towards-or-away misreading that lasts several frames. Steps 4, 7 and 8, the fixed crop region in step 2 and the joint-space form of step 5 are our own designs, and step 6 is our own idea. Treat each as a hypothesis for section 5.

**Before the network**

1. **Calibrate the webcam once, in the exact capture mode we run, and pass its intrinsics to every model.**
   * The capture mode means resolution, aspect ratio and frame rate, with autofocus and zoom off. A 60 fps mode may use a different crop of the sensor and then needs its own calibration.
   * InstantHMR's fallback focal length matches a 45° horizontal field of view at 16:9. With a typical webcam (60–70° horizontal) the person would be placed about 1.4–1.7 times too far.
   * The Multi-HMR paper measured the error in distance to the person falling from 522 to 318 mm on 3DPW when the camera was known.
   * For a centred person the gain in pose itself is small (about 1 mm on EMDB in CameraHMR's ablation). Calibration matters here because steps 5 and 6 need a true focal length.
2. **Hold the crop box steady.** With one operator, run the detector rarely and keep a fixed or slowly adapting region. A box that breathes from frame to frame changes the crop and can show up as 3D flicker, though no paper isolates how much. A box that follows the keypoints may wander when the legs are out of frame, so test it on our framing.
3. **Fix exposure and light.** Fast forearm and hand motion blurs at long exposures, and no project reports how blur affects its model. It is the cheapest cause to rule out before blaming the model. Use 60 fps if the camera can.

**Around the network**

4. **Freeze the operator's body shape and bone lengths** after a 2–3 s calibration pose. InstantHMR, SAM 3D Body and Fast SAM 3D Body all re-estimate them every frame.
   * With a calibrated camera and fixed bone lengths, the 2D foreshortening of a bone gives the size of its lean in depth, though not its direction (towards or away).
   * The size is only well determined when the bone leans well out of the image plane. For a 28 cm upper arm lying nearly flat to the camera, a 1 cm error in its 2D length swings the lean by about 15°.
   * Our earlier experiment (the "Rebuild arm depth" switch) hit exactly this. It rebuilt each arm segment's depth from its 2D length and kept MediaPipe's towards-or-away sign. It cut the worst-10% direction error from 68° to 53° but more than doubled joint jitter ([measurements](robot-hands.md)).
   * So bone lengths should enter as a soft term in the fit of step 5, not as a hard square-root rebuild.
5. **Fit the arm to the 2D keypoints every frame, with temporal terms.** Our hypothesis for why the rebuild experiment only half-worked: without temporal terms nothing chooses between the two mirror solutions.
   * The classic recipe (VNect, 2017) minimises four things together: distance to the network's 3D pose (weight 1), 2D reprojection error (weight 44), acceleration (0.07) and velocity along the depth axis (0.11). The last term exists specifically to counter single-camera depth error.
   * VNect is the only published precedent, and its authors still report depth jitter.
   * Running the fit directly in G1 joint space, with joint limits as bounds, is our own adaptation.
6. **Use the hand as a depth cue (our own idea, untested).** A hand of known size looks about 1.5 times larger when it reaches 0.5 m towards a camera 1.5 m away. It is the only cheap single-camera measurement that observes arm depth directly, and it is strongest in the pose that fails today.
   * WiLoR already returns the hand's scale in its crop, so a wrist distance costs no extra inference.
   * It is not usable as it stands. Our WiLoR service converts with a nominal focal length (5000/256 × image size), not the camera's, and the operator's hand size is not known.
   * To make it usable: rescale with the calibrated focal length and measure the operator's hand size once in a known pose.
   * Expect it to weaken when the hand is blurred, curled into a fist, partly out of frame or far away. Include those cases in the test.

**After the network**

7. **A validity gate that freezes the robot.** None of the five models gives a 3D confidence. NLF gives one uncertainty value per joint (no documented scale) and MediaPipe a visibility score per landmark. Use the tracker's own signal where it has one, and add independent checks, with one flag per arm:
   * exactly one person, with a steady box;
   * 2D keypoint scores, and whether the arm's keypoints are in frame;
   * the gap between the projected 3D pose and an independent 2D estimate (this catches wrong 2D, not a wrong depth direction);
   * bone length against the calibrated length, for models that output free 3D points (MediaPipe, RTMW3D, NLF's joints). A rigged model cannot change its bone lengths, so this check is silent for InstantHMR and SAM 3D Body;
   * limb speed and depth-direction jumps;
   * a prediction check: reject a measurement that is far from where a constant-velocity filter on the joint angles expects it, coast on the prediction and count the rejected frames;
   * disagreement between two crops, or between a crop and its mirror image;
   * disagreement between the body model's wrist depth and the hand-size depth of step 6;
   * hand checks: WiLoR's detection score, plus the four tests SAM 3D Body applies before trusting a hand (wrist angle agrees with the body, hand box large enough, hand keypoints inside the box, the two 2D wrist positions agree).

   Of these, only the jump test, the prediction check and the hand cue can see a towards-or-away flip.

   When an arm's gate closes (all values are our starting points):
   * Hold that arm's last good pose. After a timeout (start with 0.5 s), return slowly to neutral.
   * Reopen only after several good frames, and blend back over 2–3 s with the joint speed cap still applied. Published systems use 2–5 s.
   * If the operator's arm has moved far from the held pose (say more than 20°), have the operator match the robot's pose before control resumes, as at arming.
8. **Treat a depth-direction flip as an event,** not as noise. A forearm cannot swing from towards to away in one frame, so a jump means one of the two readings is wrong. Waiting does not tell which, because the misreading we are fighting itself lasts several frames. Close the gate on the jump and reopen only when an independent cue confirms the new reading (the hand-size depth or a second camera), or when the reading returns to the held pose. Until the hand cue is validated this rule is unproven.
9. **Filter joint angles lightly, last, and only behind the gate.**
   * Our Stabilizer already tried a speed-adaptive low-pass on MediaPipe arm directions. It was worse on both jitter and error, because a depth glitch looks like a fast move and opens the filter. One-Euro is the same kind of filter, so it must never see ungated glitches.
   * InstantHMR's values (minimum cutoff 12 Hz, beta 0.5) were tuned for its own joint angles at 30 fps. At 20 fps that cutoff passes about 80% of each new sample, so it does almost nothing.
   * Choose the cutoff on our still-hold clips (a few hertz is a reasonable first guess), check the lag on the fast-reach clips, and keep a fixed-cutoff low-pass as the baseline to beat.
   * What to expect: InstantHMR's README claims about a third less jitter for under half a frame of delay (one source, not replicated). A harder-tuned causal One-Euro filter cut acceleration error on Human3.6M five-fold (19.2 to 3.8 in the SmoothNet supplement), at a lag the table does not report. The 14- to 19-fold reductions (Savitzky-Golay, SmoothNet) need future frames.

**On the robot side**

10. **Hard limits regardless of what vision says.** See section 6.

### What will not fix it

* **More smoothing.** Depth that is wrong for several frames is a bias, not noise. A low-pass only delays it. MediaPipe already applies a One-Euro filter to its 3D landmarks in the single-pose video mode we use.
* **Estimating the field of view per frame.** It adds its own flicker. We own the camera, so calibrate once.
* **Averaging over mirrored or shifted crops.** It averages noise, not a consistent misreading. (Their disagreement is still a useful gate signal.)
* **Mask prompts.** They help in crowded scenes, not with one operator.

Unproven rather than ruled out: a general depth-estimation model. The best are off by 13–16% in absolute depth, which is 13–40 cm over our 1–2.5 m range, and nobody has measured them on limbs. One cheap test is worth running: does hand-minus-torso depth from a small model have the right sign in the frames where the pose model flips?

One fix sits outside the single-camera constraint: a second camera. It is what the Fast SAM 3D Body authors used, and it is also the easiest source of ground truth for our experiments.

## 4. Datasets

### Our own benchmark decides

No public set contains a frontal webcam at 1–2.5 m, a waist crop and arms reaching towards the lens. Record 12–15 minutes with the real webcam:

* **Who and where:** two or three people if possible, at about 1.0, 1.75 and 2.5 m, in two lighting conditions, seated and standing.
* **What:** static holds, slow sweeps, reaches towards the camera at three speeds, touching marks at measured positions, crossing hands, hands leaving the frame.
* **Split:** set some takes aside as a test set before any tuning. Tune filters and gate thresholds on the other takes only.

Ground truth options, cheapest first:

| Option | What it gives | Accuracy to expect |
|---|---|---|
| Reach to marks at tape-measured positions, or a printed marker cube on the wrist | True wrist position at known points, same camera | Depends on marker size; weak along depth with one camera |
| **Two extra cameras, triangulated** (Pose2Sim, BSD-3-Clause) | Full upper-body 3D. Cameras off to the side see our depth axis directly | Centimetre level, and already filtered: use it for depth and direction error, not as a shake reference. Record at 60 fps or more. Its 2D detector is from the same family as RTMW3D, so their errors correlate |
| Vive trackers strapped to wrists and elbows | 6-DoF wrist reference at about 90 Hz, also measures latency | 1–3 cm in fast motion |
| Rendered clips (we already render the robot with known angles) | Exact ground truth for scripted reaches | Exact, but the subject is a robot, so models trained on people may behave differently. Use them to test the harness. For exact-truth ranking, render a human avatar (BEDLAM 2.0 pipeline) |
| A session in an optical motion-capture lab | A permanent private benchmark | Millimetres |

### Public datasets worth using

| Dataset | Ground truth | Use it for | Access and licence | Trained on it (not a fair test) | Limits |
|---|---|---|---|---|---|
| **[RICH](https://rich.is.tue.mpg.de/)** (test split) | Body fitted to several static 4K cameras | Accuracy on real video from fixed cameras | Registration, non-commercial | NLF; Fast SAM 3D Body's SMPL converter | The reference is fitted and smoothed, so small shake differences mean little |
| **[EMDB](https://eth-ait.github.io/emdb/)** | Body-worn sensors, 2.3 cm, official jitter metric | The one benchmark no candidate model trained on; SAM 3D Body and InstantHMR publish on it | Needs a university affiliation | Only Fast SAM 3D Body's SMPL converter | Hand-held moving camera, no hands |
| **[Fit3D](https://fit3d.imar.ro/)** (training subjects) | Vicon markers, 50 fps, 4 static cameras | Clean shake and filter-lag measurement on slow, controlled limb motion | Registration, non-commercial | NLF | Full-body exercise footage |
| **[3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/)** (test) | Body-worn sensors plus video | Checking that our harness reproduces published numbers | Direct download, non-commercial | SAM 3D Body family, WHAM, GVHMR (training split); Fast SAM 3D Body's SMPL converter (test split) | — |
| **SPEC-MTP, HuMMan-p3** ([annotations](https://huggingface.co/datasets/WenjiaWang/Zolly_release)) | SPEC-MTP: real close-ups at 0.5–2 m with a calibrated focal length and a fitted body, not measured. HuMMan: body fitted to several depth cameras | The only real sets that score distance to the camera at close range; general models are off by 0.9–2.6 m there | Annotations open. HuMMan images non-commercial; SPEC-MTP image licence not confirmed | NLF (HuMMan) | Still images, so no shake measurement |
| **[UBody](https://osx-ubody.github.io/)** | Fitted, not measured | Robustness on waist-cropped people facing a camera | Request form; no licence stated | RTMW3D and related 2D models | Not a depth reference |
| **[OakInk2](https://oakink.net/v2/)** | Optical markers on upper body and both hands, 3 fixed cameras, 30 fps, 848×480 | Arms, wrists and hands together | Open download, CC BY-SA 4.0. Reading out joints needs the SMPL-X and MANO model files (registration, non-commercial) | None known: it is in neither WiLoR's nor SAM 3D Body's training list | Table-top object handling, markers visible. Annotations are marked preview and may change |
| **[ARCTIC](https://arctic.is.tue.mpg.de/)** | Vicon, body and both hands, 8 fixed cameras | Arm chain of body models | Registration, non-commercial. 649 GB at full resolution | WiLoR, NLF | Test ground truth is hidden |
| **[BEDLAM 2.0](https://bedlam2.is.tue.mpg.de/)** | Synthetic, exact | Exact-truth shake and depth; a pipeline to render our own close-range clips | Registration, non-commercial. About 160 GB as video, 11 TB as images | None of the five. GVHMR has checkpoints trained on it, which matters if GVHMR is the offline reference | Depth maps for 44% of images |

Who trained on what (so we do not test a model on its own training data):

* **SAM 3D Body and Fast SAM 3D Body:** 3DPW, COCO, MPII, AI Challenger, SA-1B, Ego-Exo4D, EgoHumans, Harmony4D, DexYCB, InterHand2.6M, Re:InterHand, Goliath.
* **Fast SAM 3D Body's add-ons:** the smoother also saw AMASS. The fast MHR-to-SMPL converter was trained on 3DPW (test split), EMDB, RICH and AIST++. Score this model from its MHR keypoints, not through that converter.
* **InstantHMR:** SA-1B, AI Challenger, Harmony4D, COCO, MPII. It used 3DPW's validation split to pick checkpoints, and tuned its filters on that split and on EgoHumans.
* **NLF:** about 45 sets, including RICH, ARCTIC, Fit3D, HuMMan, Human3.6M and TotalCapture.
* **RTMW3D:** 14 2D sets plus H3WB (Human3.6M images), UBody and DNA-Rendering.
* **GEM-X:** its body weights start from SAM 3D Body, so the same list applies.
* **WiLoR (our hand model):** ARCTIC, DexYCB, InterHand2.6M, Re:InterHand, HOT3D, FreiHAND, HO-3D and more.
* **Sapiens2:** Meta-internal data only.

### Datasets for the robot side

These have no video of the person. They test the half of the pipeline after pose estimation.

| Dataset | What it gives | Licence |
|---|---|---|
| **[Unitree G1 whole-body teleoperation sets](https://huggingface.co/datasets/unitreerobotics/G1_WBT_SMPL_Inspire_Pick_Vegetables)** | Real teleoperation on our hardware: human pose (SMPL), G1 29 joint angles and Inspire hand commands. Reference for joint conventions, hand ranges and what smooth commands look like. Root quaternion is (w, x, y, z) here but (x, y, z, w) in the two retargeting sets below. How the human pose was captured is not documented | Apache-2.0 |
| **[Unitree LAFAN1 retargeting](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)** | High-quality G1 joint trajectories from motion capture | Treat as non-commercial |
| **[MOSAIC](https://huggingface.co/datasets/BAAI-Humanoid/MOSAIC_Dataset)** | Human pose and matching G1 motion made with the open GMR retargeter | CDLA-Permissive-2.0 |
| **[AMASS retargeted to G1](https://huggingface.co/datasets/fleaven/Retargeted_AMASS_for_robotics)** | G1 joint angles for motion-capture clips, at mixed source frame rates. For the TotalCapture part the matching 60 Hz video exists, but it needs a research-only agreement signed off by an organisation, and time alignment has to be redone. Not a fair test for NLF | The card says CC BY 4.0, but the AMASS source data is non-commercial. Treat as non-commercial |

### Metrics

Standard benchmark metrics hide our failure, so report these alongside them:

* **Limb direction error.** The angle between the estimated and true upper-arm and forearm directions. This is exactly what our retargeter consumes, and it is comparable across models with different skeletons.
* **Depth-axis error and reach-direction error rate.** The share of frames where the wrist is on the wrong side of the shoulder along the camera axis.
* **Failure bursts.** How often the error stays over a threshold for several frames in a row, and the longest run. Averages hide these, and they are the safety problem. Section 5 gives a starting threshold.
* **Shake.** Acceleration error against ground truth in m/s² (1 mm/frame² at 30 fps is 0.9 m/s²), and the spread of each joint while the person holds still.
* **Bone-length variation.** Needs no ground truth; for models that output free 3D points, depth errors show up as limbs changing length.
* **Robot joint-angle error after retargeting,** and commanded speed, acceleration and jerk in MuJoCo.
* **Latency** from frame capture to command, median and 95th percentile, measured on this laptop.
* **Freeze-signal quality.** How many bad frames the gate misses and how many good frames it freezes.

Do not rank on error after alignment alone. The alignment removes the depth and rotation errors that send the robot's arm to the wrong place.

## 5. Experiment plan

1. **Feasibility on this laptop, and a first look at the failure.**
   * Calibrate the webcam in the capture mode we run.
   * Install InstantHMR in a new Python 3.11 or 3.12 environment. Its pinned ONNX Runtime does not install on the Python 3.10 our environments use. Either pass our own person box to the model and skip PyTorch, or install the CUDA 12.8 build of PyTorch.
   * Measure fps and capture-to-pose latency with WiLoR and MuJoCo running.
   * Then spend ten minutes on the failure itself: reach towards the camera at three speeds and compare its arm directions with MediaPipe's in the MuJoCo view. If it flips as MediaPipe does, move NLF-L and the hand depth cue ahead of the harness work.
   * Decide how to get the SAM 3D Body weights: request access from Meta (this needs your own Hugging Face account and your acceptance of Meta's terms), or use an ungated safetensors copy under the same licence. Nothing else waits on this.
2. **Harness.**
   * Wrap each model as a function from one frame to shoulder, elbow and wrist positions for each arm, relative to the shoulder midpoint, in camera axes. Record which landmark each model uses for each joint; limb directions tolerate small differences.
   * MediaPipe's 3D output is hip-centred and has no camera-frame position, so absolute distance is scored only for models that give it.
   * Save raw per-frame outputs so filters can be swept offline. Our existing recorded-motion harness already does the offline part.
   * Replay each recording at capture speed and compare every output with the reference at the moment the output became available, not the moment its frame was captured, so a slow model is charged for its delay.
3. **Reference rig and own benchmark.** Budget one to two days for the rig.
   * Add two cameras, about 45° to the left and right of the webcam, at 60 fps or more, so each arm is seen by two cameras that do not look along it. One camera at the side cannot see the far arm behind the torso.
   * Calibrate all cameras together with a ChArUco board. Start every take with a clap or a sharp vertical arm movement for time alignment.
   * Check the triangulated reference against the tape-measured marks before trusting it.
   * Record the routine from section 4 and set the test takes aside.
4. **Hand depth cue check.** It needs only WiLoR, the calibrated focal length and the reference rig. Compare the hand-size wrist distance with the reference on the reach clips.
5. **Model comparison on the recordings.** Every model gets the calibrated intrinsics and the same fixed box, and no other processing.
   * Native on Windows: MediaPipe (control), RTMW3D through rtmlib, and InstantHMR medium in three variants (fit off; fit on with one crop; fit on with two crops).
   * NLF-L: use the latest patched TorchScript file. Untested on this GPU.
   * Fast SAM 3D Body, body-only, code from 2026-09-29 or later. Its setup is Linux shell, so run it in one WSL2 Ubuntu environment with CUDA, on recorded files replayed in capture order (WSL2 does not see the webcam by default). If the weights are not in hand within a week, drop it from this pass; the side cameras are the reference, so nothing else depends on it.
   * Optional: the GEM-SMPL webcam demo in the same WSL2 environment, with its weight download pinned to the old revision. GEM-X waits until its half-body issue is fixed.
   * One extra row: InstantHMR with its fallback focal length, to show what calibration is worth.
6. **Processing comparison on the best two models,** adding one step at a time: frozen bone lengths, per-frame fit with temporal terms, hand depth cue (if step 4 validated it), gate, joint-angle filter. Run a per-frame detector box once as an ablation.
7. **Robot-space scoring** in MuJoCo. Push ground-truth and estimated joints through the same retargeter and compare joint angles, speed, acceleration and jerk.
8. **Fault injection and the go/no-go test.**
   * Replay sessions in MuJoCo through the real command path at the real-robot speed cap (0.5 rad/s, not the simulator's current 2.0).
   * Inject depth flips, frozen frames, dropped frames and a second person.
   * Add a closed-loop task check such as time to touch a target (TeleOpBench is the reference protocol).
   * Go to the robot only when peak joint speed stays under the cap, self-collision distance stays above a set minimum and the time from fault to freeze is under a set limit.
9. **Public sets** for the questions our recordings cannot answer.
   * Fit3D (training subjects) for shake against marker ground truth.
   * RICH for accuracy on fixed cameras; read its shake numbers as indicative only.
   * OakInk2 for wrists, SPEC-MTP for close-range distance.
   * Score upper-body joints only, and repeat each set with the frames cropped at the waist and at mid-thigh.
   * Leave NLF out of the RICH and Fit3D rankings, because it trained on both.

Proposed pass criteria (our starting values; tune them on the tuning takes and report on the test takes):

1. **Speed.** Causal. Body stream at least 20 fps with WiLoR and MuJoCo running. Capture-to-command latency at most 150 ms at the 95th percentile. Measure this without the current Stabilizer (7-sample median, 0.25 s low-pass, 10° hold), which alone adds more than 150 ms and which the new stack would replace.
2. **Failure burst, defined.** Three or more consecutive frames with the upper-arm or forearm direction more than 30° off the reference, or with the wrist on the wrong side of the shoulder along the camera axis.
3. **Gate.** Every failure burst in the reach clips is frozen within three frames of its start, and the gate is closed for no more than 5% of the frames that are within 15° of the reference. Without the second limit, a gate that always freezes would pass.
4. **Ranking.** Among stacks that pass, rank by 95th-percentile limb direction error, then still-hold spread.

## 6. Safety on the robot side

No published single-camera teleoperation system gives a safety guarantee, and none of the five models reports when it is wrong. A wrong depth for a forward-reaching arm maps to the robot's hand moving towards its own chest or head. Whatever model wins, the layers below make a remaining vision error slow and bounded instead of a jump. The software named here has permissive licences.

Our console currently refuses camera teleoperation and arm streaming on the live robot. Everything below is what has to be in place before that is lifted.

**Limits on the command**

* **IK with limits built in.** [mink](https://github.com/kevinzakka/mink) (Apache-2.0, MuJoCo-based) solves IK with joint range, velocity and self-collision limits. It has a G1 example and would replace our plain damped least-squares solver. mink 1.4.0 needs Python 3.11 or newer and our environments run Python 3.10, so the app has to move to a newer Python first.
* **Jerk-limited targets.** [Ruckig](https://github.com/pantor/ruckig) (MIT community version) turns any target jump into a motion with bounded speed, acceleration and jerk. The free version cannot follow a moving target, so it adds a following lag that we have to measure in MuJoCo, and no camera teleoperation system we found reports using one. Fallback: a joint-speed clip plus a critically damped second-order filter.
* **A conservative speed cap for first real-robot runs.** Unitree's own arm example uses 0.5 rad/s. Our simulator currently allows 2.0 rad/s, so rehearse in simulation at the real cap.
* **Soft low-level control.** Send arm commands through Unitree's `rt/arm_sdk` with its blending weight ramped in, low gains (Unitree's code uses kp 60–80 and kd 1.5–3 on shoulder and elbow, kp 40 and kd 1.5 on wrists) and gravity feed-forward torque, so target noise is not amplified into shaking.

**Starting, stopping and faults**

* **Arming.** Keep what we have (countdown, 0.4 s lease, weight ramp, end gesture) and add a check that the operator's pose is close to the robot's before control starts. Blend in slowly at the start and at every gate reopening; published systems blend over 2–5 s.
* **Watchdogs stop the arms only.** On stale frames, joint speed over the limit, motor temperature or motor errors: freeze the arm targets, then ramp the `rt/arm_sdk` weight to 0 over 1–2 s so Unitree's controller takes the arms back. Our teleop code already does this when the body is lost.
* **Do not use the whole-robot damping state as the automatic stop.** A free-standing G1 in damping goes down. Keep damping for the operator's emergency stop on the remote, and only with the robot on a gantry or hoist.
* **Hands.** Hold the last grasp when the hand is lost, and rate-limit finger commands.
* **Operator lock.** Lock onto one person at start and close the gate if the box jumps or a second person appears. When robot and person share the view, the robot itself can be detected as a person; the Fast SAM 3D Body publisher has an option meant for this case.

**Rollout**

* **Simulation first, through the identical command path,** with the fault injection and go/no-go test of section 5, step 8.
* **First real-robot runs:** robot on a gantry or hoist, nobody within arm's reach plus a margin, remote in hand for the emergency stop. Raise the limits step by step.

The closest published analogue to our current pipeline, MediaPipe driving a G1 (Tan et al., 2026), reports the same weakness we see: errors grow for motion along the camera axis.

## 7. Open risks

* **Nothing is measured on this laptop.** No source reports any of these models on an RTX 5080 laptop GPU or on Windows with an RTX 50-series card.
* **InstantHMR is days old.** Its strongest claims come from the authors' README, and its comparison harness was written with an AI coding assistant and has not been replicated.
* **Several candidates need Linux.** Fast SAM 3D Body and the GEM-SMPL demo have shell-only setups. The plan runs them under WSL2 on recordings; a live test of either needs more work.
* **Licences.** Our pipeline is already non-commercial, because WiLoR's weights are. If that ever has to change, the clean options are narrow: MediaPipe, InstantHMR's weaker commercial variant, and SAM 3D Body or GEM-X under Meta's SAM License terms. Most datasets above forbid commercial use, including training.
* **Depth from one camera may stay ambiguous for some poses.** The authors of the closest working system added a second camera. The hand depth cue is untested, so plan for the gate to carry the hard cases and keep a second webcam as the fallback.
* **Sections 3 and 6 rest partly on single-source research,** and most of the recommended stack is our own design. The experiment decides.

## Sources

Main primary sources, beyond the links above:

* InstantHMR: [README](https://github.com/Naturalpad-studio/InstantHMR/blob/main/README.md), [training notes](https://github.com/Naturalpad-studio/InstantHMR/blob/main/training/README.md), [filters](https://github.com/Naturalpad-studio/InstantHMR/blob/main/instanthmr/smoothing.py)
* Fast SAM 3D Body: [deployment guide](https://github.com/yangtiming/Fast-SAM-3D-Body/blob/main/docs/realworld_deployment.md), [drift issue](https://github.com/yangtiming/Fast-SAM-3D-Body/issues/10), [accuracy fix](https://github.com/yangtiming/Fast-SAM-3D-Body/pull/17)
* SAM 3D Body: [video support issue](https://github.com/facebookresearch/sam-3d-body/issues/32), [MHR body rig](https://github.com/facebookresearch/MHR), [SAM3DBody-cpp](https://github.com/AmmarkoV/SAM3DBody-cpp)
* Sapiens2: [licence](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md), [video instability issue](https://github.com/facebookresearch/sapiens2/issues/11)
* NLF: [paper](https://arxiv.org/abs/2407.07532)
* Processing: [VNect](https://arxiv.org/abs/1705.01583), [One-Euro filter](https://gery.casiez.net/1euro/), [SmoothNet](https://github.com/cure-lab/SmoothNet), [BLADE (close-range)](https://github.com/NVlabs/BLADE)
* Robot side: [GMR retargeter](https://github.com/YanjieZe/GMR), [SONIC controller](https://github.com/NVlabs/GR00T-WholeBodyControl), [Unitree xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate), [MediaPipe on a G1 (Tan et al.)](https://www.techscience.com/cmc/v89n1/68392/html), [TeleOpBench](https://arxiv.org/abs/2505.12748)
* Ground truth tools: [Pose2Sim](https://github.com/perfanalytics/pose2sim)
