import torch
import diffusers

COMPUTE_DTYPE = torch.bfloat16
FLUX_MAX_SEQ_LEN = 512
FLUX_ENCODER_LAYERS = [10, 20, 30]
PIPELINES = {
    "flux":   ("Flux2KleinPipeline", "black-forest-labs/FLUX.2-klein-4B", dict(torch_dtype=COMPUTE_DTYPE)),
    "zimage": ("ZImagePipeline", "Tongyi-MAI/Z-Image-Turbo", dict(torch_dtype=COMPUTE_DTYPE, low_cpu_mem_usage=False)),
    "sdxl":   ("AutoPipelineForText2Image", "stabilityai/sdxl-turbo", dict(torch_dtype=torch.float16, variant="fp16")),
}


def load_pipeline(model_name: str):
    class_name, repo, kwargs = PIPELINES[model_name]
    print(f"Loading {class_name} from '{repo}'...")
    pipe = getattr(diffusers, class_name).from_pretrained(repo, **kwargs).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print("✓ Pipeline loaded successfully.")
    return pipe


def encode_flux(pipe, text):
    embeds, _ = pipe.encode_prompt(prompt=text, max_sequence_length=FLUX_MAX_SEQ_LEN,
                                   text_encoder_out_layers=FLUX_ENCODER_LAYERS)
    return embeds


def encode_zimage(pipe, text):
    embeds, _ = pipe.encode_prompt(prompt=text)
    if isinstance(embeds, list):
        embeds = embeds[0].unsqueeze(0)
    return embeds


def encode_sdxl(pipe, text):
    embeds, *_ = pipe.encode_prompt(prompt=text, prompt_2=text, device="cuda", num_images_per_prompt=1,
                                    do_classifier_free_guidance=False)
    return embeds 


ENCODERS = {"flux": encode_flux, "zimage": encode_zimage, "sdxl": encode_sdxl}


def pool(embeds: torch.Tensor, pooling: str) -> torch.Tensor:
    return embeds.mean(dim=1) if pooling == "mean" else embeds[:, -1, :]


def embed_prompt(pipe, model_name: str, text: str, pooling: str) -> torch.Tensor:
    return pool(ENCODERS[model_name](pipe, text).to(torch.float32), pooling)