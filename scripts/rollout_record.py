"""Frame/video recorder for scripts/rollout.py (env 0 only, policy camera images).

No Isaac Sim imports: it only needs numpy and imageio (PNG) / imageio-ffmpeg (mp4).
Per counted episode it writes
    <dir>/ep<NNN>_<status>/f<step>.png      one frame every `every` env steps, cameras side by side
    <dir>/ep<NNN>_<status>/final.png        the last frame seen before the episode ended
    <dir>/ep<NNN>_<status>.mp4              all of the above in order (if the encoder works)
status is succeeded / failed / aborted, known only when the episode ends, so frames go to a temporary
directory first and are renamed in `finish`.
"""

import os
import shutil

import numpy as np


class EpisodeRecorder:
    def __init__(self, out_dir: str, every: int, camera_keys: list[str], fps: float):
        self.out_dir = out_dir
        self.every = max(1, int(every))
        self.camera_keys = list(camera_keys)
        self.fps = max(1.0, float(fps))
        os.makedirs(out_dir, exist_ok=True)
        self.episode = None
        self.tmp_dir = None
        self.frames: list[str] = []
        self.last = None  # last frame (array) seen, saved as final.png
        self.last_step = -1
        self.last_saved_step = -1

    def begin(self, episode_index: int) -> None:
        self.episode = episode_index
        self.tmp_dir = os.path.join(self.out_dir, f"ep{episode_index:03d}_recording")
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        os.makedirs(self.tmp_dir)
        self.frames = []
        self.last, self.last_step, self.last_saved_step = None, -1, -1

    def _compose(self, obs: dict) -> np.ndarray:
        imgs = []
        for key in self.camera_keys:
            img = obs[key][0].detach().cpu().numpy()  # env 0: (H, W, C)
            imgs.append(np.clip(img[..., :3], 0, 255).astype(np.uint8))
        height = max(i.shape[0] for i in imgs)
        imgs = [np.pad(i, ((0, height - i.shape[0]), (0, 0), (0, 0))) for i in imgs]
        return np.concatenate(imgs, axis=1)

    def add(self, step: int, obs: dict) -> None:
        """Call before env.step with the observation the policy sees; keeps every `every`-th step."""
        if self.episode is None:
            return
        import imageio.v2 as imageio

        frame = self._compose(obs)
        self.last, self.last_step = frame, step
        if step % self.every == 0:
            path = os.path.join(self.tmp_dir, f"f{step:05d}.png")
            imageio.imwrite(path, frame)
            self.frames.append(path)
            self.last_saved_step = step

    def finish(self, status: str) -> None:
        if self.episode is None:
            return
        import imageio.v2 as imageio

        if self.last is not None:
            path = os.path.join(self.tmp_dir, "final.png")
            imageio.imwrite(path, self.last)
            if self.last_step != self.last_saved_step:
                self.frames.append(path)
        name = f"ep{self.episode:03d}_{status}"
        final_dir = os.path.join(self.out_dir, name)
        shutil.rmtree(final_dir, ignore_errors=True)
        os.rename(self.tmp_dir, final_dir)
        frames = [os.path.join(final_dir, os.path.basename(p)) for p in self.frames]
        mp4 = os.path.join(self.out_dir, name + ".mp4")
        try:
            with imageio.get_writer(mp4, fps=self.fps, codec="libx264", macro_block_size=1, quality=7) as writer:
                for p in frames:
                    writer.append_data(imageio.imread(p))
            print(f"[record] episode {self.episode} {status}: {len(frames)} frames -> {mp4}", flush=True)
        except Exception as exc:  # keep the PNGs even if the encoder is missing
            print(f"[record] episode {self.episode} {status}: mp4 failed ({exc}); PNGs kept in {final_dir}", flush=True)
        self.episode = None
