# MESSI · live in your browser

Interactive demo of MESSI (Multi-Expert Soccer Skill Integration): a physics-based humanoid soccer controller running
entirely in the browser. MuJoCo 3.12 (WebAssembly) simulates the character and the ball, and the distilled
eight-skill student policy with its transition adapter runs through onnxruntime-web, at 60 Hz, on your device.

**Play:** https://xiaogangpeng.github.io/messi-demo/

- **Free play.** Dribble around the futsal court. With no direction held, the player leaves the ball and stands. Move off the ball (hold Q, or HOLD FACING on a phone, to back-pedal or side-step); reaching the ball facing it hands control back to dribbling. Shoot, stop the ball, and get up after a fall.
- **Penalty.** A spot kick from 11 m. Pick the foot and the technique, set power, direction and height (or tap the goal), then shoot.
- Desktop: keyboard. Phones: joystick and buttons (landscape is best).

The policies used here were fine-tuned in MuJoCo for this demo; the paper's results use Isaac Lab (PhysX).
Third-party libraries (three.js, MuJoCo WASM, onnxruntime-web) load from jsDelivr.
