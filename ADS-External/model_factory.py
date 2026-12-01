import torch
from transformers import AutoConfig, AutoTokenizer, T5EncoderModel, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from model import AttributeDistributionSurrogate


def build_model(config) -> tuple:
    """Instantiate and return (model, tokenizer) from a Config object."""
    model_name = config.model["name"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    hf_config = AutoConfig.from_pretrained(model_name)
    hf_config.tie_word_embeddings = config.model.get("tie_word_embeddings", False)
    tokenizer = AutoTokenizer.from_pretrained(model_name, legacy=False)
    encoder = T5EncoderModel.from_pretrained(
        model_name,
        config=hf_config,
        quantization_config=bnb_config,
        device_map="auto", 
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    encoder = prepare_model_for_kbit_training(
            encoder,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_cfg = LoraConfig(
        r=config.lora["r"],
        lora_alpha=config.lora["alpha"],
        target_modules=config.lora["target_modules"],
        lora_dropout=config.lora["dropout"],
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )   
    encoder = get_peft_model(encoder, lora_cfg)

    model = AttributeDistributionSurrogate(
        encoder_model=encoder,
        hidden_dim=config.model["hidden_dim"],
        dropout=config.model["dropout"],
        output_dim=config.model["output"]
    )
    return model, tokenizer
