"""SAM 2.1 outlines, prompted by label boxes or by hand marks. Never by detections."""

import numpy as np

MODEL = "facebook/sam2.1-hiera-small"  # Apache-2.0
REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"


class Segmenter:
    def __init__(self):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.processor = Sam2Processor.from_pretrained(MODEL, revision=REVISION)
        self.model = Sam2Model.from_pretrained(MODEL, revision=REVISION).to("cuda").eval()

    def _run(self, images, **prompts) -> list[np.ndarray]:
        torch = self.torch
        rgb = [i[:, :, ::-1].copy() for i in images]
        inputs = self.processor(images=rgb, return_tensors="pt", **prompts).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            out = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"].cpu())
        return [m.numpy()[:, 0].astype(bool) for m in masks]

    def people(self, crops: list[np.ndarray], boxes: list, batch: int = 16) -> list[np.ndarray]:
        """One mask per crop, from the person's labelled box inside that crop."""
        out = []
        for s in range(0, len(crops), batch):
            part = [[list(map(float, b))] for b in boxes[s : s + batch]]
            out += [m[0] for m in self._run(crops[s : s + batch], input_boxes=part)]
        return out

    def marked(self, image: np.ndarray, points: list, labels: list, box=None) -> np.ndarray:
        """Mask of one hand-marked object: points with label 1 (on it) or 0 (off it)."""
        prompts = {"input_points": [[points]], "input_labels": [[labels]]}
        if box:
            prompts["input_boxes"] = [[list(map(float, box))]]
        return self._run([image], **prompts)[0][0]
