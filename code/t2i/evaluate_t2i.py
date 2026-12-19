"""Renderer used by v2, extracted from the earlier eight-attribute pipeline."""
import os
from pathlib import Path
import torch
from v2.layout import ROOT as WORKSPACE
MODELS = (WORKSPACE / 'models')


class FluxRealizer:
    """FLUX.1-schnell with text encoders kept on CPU and moved to the GPU only to embed unseen prompts (cached)."""

    def __init__(self, path, dev):
        from diffusers import FluxPipeline
        self.pipe = FluxPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.enable_slicing()
        self.pipe.transformer.to(dev); self.pipe.vae.to(dev)
        self.dev, self.cache = dev, {}
        self.text_dev = os.environ.get('FLUX_TEXT_DEV', 'cpu')  # e.g. cuda:1: encode prompts on a second GPU
        if self.text_dev != 'cpu':
            self.pipe.text_encoder.to(self.text_dev); self.pipe.text_encoder_2.to(self.text_dev)
        # diffusers infers the execution device from the first module it finds (a text encoder); pin it to the transformer's
        type(self.pipe)._execution_device = property(lambda _s, d=torch.device(dev): d)

    @torch.no_grad()
    def embed(self, prompts):
        """Prompt embeddings: precomputed table (flux_prompt_cache.pt) first, CPU text encoders for anything else."""
        if not self.cache and (MODELS/'flux_prompt_cache.pt').exists():
            self.cache = torch.load(MODELS/'flux_prompt_cache.pt', weights_only=False)
        new = sorted(set(prompts)-self.cache.keys())
        for s in range(0, len(new), 32):
            pe, pooled, _ = self.pipe.encode_prompt(prompt=new[s:s+32], prompt_2=None, device=self.text_dev, max_sequence_length=128)
            for i, q in enumerate(new[s:s+32]):
                self.cache[q] = (pe[i].cpu().clone(), pooled[i].cpu().clone())
        return (torch.stack([self.cache[q][0] for q in prompts]).to(self.dev),
                torch.stack([self.cache[q][1] for q in prompts]).to(self.dev))

    def __call__(self, prompt, num_inference_steps, guidance_scale, height, width, generator, output_type):
        pe, pooled = self.embed(prompt)
        return self.pipe(prompt_embeds=pe, pooled_prompt_embeds=pooled, num_inference_steps=num_inference_steps,
                         guidance_scale=guidance_scale, height=height, width=width, generator=generator,
                         output_type=output_type, max_sequence_length=128)


def load_t2i(name, dev):
    if 'flux' in name:
        return FluxRealizer(MODELS/name, dev)
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained(MODELS/name, torch_dtype=torch.float16 if 'sdxl' in name else torch.bfloat16,
                                                     variant='fp16' if 'sdxl' in name else None)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    return pipe.to(dev)


