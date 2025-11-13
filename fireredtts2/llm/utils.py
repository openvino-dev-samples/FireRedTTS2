import os
import json
import torch
import torch.nn as nn
from pathlib import Path
from dataclasses import dataclass
from typing import Union
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer
from fireredtts2.llm.llm import Model, ModelArgs

from transformers import Qwen2Config, Qwen2Model
from torchtune.models.qwen2._convert_weights import qwen2_tune_to_hf

def get_config_from_model(model) -> dict:
    """
    Automatically extract configuration parameters from torchtune model
    
    Args:
        model: Model instance containing torchtune model

    Returns:
        Dictionary containing model configuration
    """
    config = {}
    # Get vocabulary size
    if hasattr(model, 'tok_embeddings'):
        if hasattr(model.tok_embeddings, 'num_embeddings'):
            config["vocab_size"] = model.tok_embeddings.num_embeddings
        elif hasattr(model.tok_embeddings, 'weight'):
            config["vocab_size"] = model.tok_embeddings.weight.shape[0]
    # Method 1: Extract information from the first layer of model.layers
    if hasattr(model, 'layers') and len(model.layers) > 0:
        first_layer = model.layers[0]
        
        # Get attention configuration
        if hasattr(first_layer, 'attn'):
            attn = first_layer.attn
            
            # Number of attention heads
            config["num_heads"] = getattr(attn, 'num_heads', 32)
            config["num_kv_heads"] = getattr(attn, 'num_kv_heads', 32)
            
            # Hidden dimension
            if hasattr(attn, 'embed_dim'):
                config["dim"] = attn.embed_dim
            elif hasattr(attn, 'q_proj'):
                # Infer from projection layer
                config["dim"] = attn.q_proj.in_features
            
            # Head dimension
            if hasattr(attn, 'head_dim'):
                config["head_dim"] = attn.head_dim
            else:
                config["head_dim"] = None  # Will be automatically calculated as dim // num_heads
        
        # Get MLP intermediate size
        if hasattr(first_layer, 'mlp'):
            mlp = first_layer.mlp
            if hasattr(mlp, 'w1'):
                config["intermediate_size"] = mlp.w1.out_features
            elif hasattr(mlp, 'gate_proj'):
                config["intermediate_size"] = mlp.gate_proj.out_features
    
    # Get number of layers
    if hasattr(model, 'layers'):
        config["num_layers"] = len(model.layers)

    # Get maximum sequence length
    if hasattr(model, 'max_seq_len'):
        config["max_seq_len"] = model.max_seq_len
    
    # tie_word_embeddings is usually False (unless explicitly set)
    config["tie_word_embeddings"] = True
    
    return config

def convert_to_hf(model):
    """
    Convert torchtune format model to HuggingFace format

    Args:
        model: Model instance containing torchtune model
    
    Returns:
        Updated model with model replaced to HF format
    """
    
    # 1. Get model's state_dict
    
    config = get_config_from_model(model)
    
    print("🔍 Detected Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    state_dict = model.state_dict()
    
    # 2. Get model configuration information
    # These parameters need to be adjusted according to your actual model configuration
    hf_state_dict = qwen2_tune_to_hf(
        state_dict=state_dict,
        num_heads=config.get("num_heads", 32),
        num_kv_heads=config.get("num_kv_heads", 32),
        dim=config.get("dim", 2048),
        head_dim=config.get("head_dim", None),
        tie_word_embeddings=config.get("tie_word_embeddings", False),
    )
    
    # 4. Create HuggingFace configuration
    hf_config = Qwen2Config(
        vocab_size=config.get("vocab_size", 30522),
        hidden_size=config.get("dim", 2048),
        intermediate_size=config.get("intermediate_size", 11008),
        num_hidden_layers=config.get("num_layers", 24),
        num_attention_heads=config.get("num_heads", 32),
        num_key_value_heads=config.get("num_kv_heads", 32),
        max_position_embeddings=config.get("max_seq_len", 32768),
        rope_theta=1000000.0,
        tie_word_embeddings=config.get("tie_word_embeddings", False),
    )
    
    # 5. Create HuggingFace model
    hf_model = Qwen2Model(hf_config)
    
    sample_key = list(hf_state_dict.keys())[0]
    has_model_prefix = sample_key.startswith("model.")
    
    if has_model_prefix:
        # If there is "model." prefix, need to remove it
        print("\n🔧 Removing 'model.' prefix...")
        cleaned_state_dict = {
            key.replace("model.", "", 1): value 
            for key, value in hf_state_dict.items()
        }
    else:
        cleaned_state_dict = hf_state_dict
    
    print(f"\n🔑 Cleaned key examples:")
    for i, key in enumerate(list(cleaned_state_dict.keys())[:5]):
        print(f"  {key}")
    
    # 6. Load converted weights
    missing_keys, unexpected_keys = hf_model.load_state_dict(
        cleaned_state_dict, strict=False
    )
    
    if missing_keys:
        print(f"\n⚠️  Missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"⚠️  Unexpected keys: {unexpected_keys}")
    
    # 7. Replace original model
    
    print("\n✅ Conversion completed!")
    
    # Release old model memory
    del model
    
    return hf_model


@dataclass
class Segment:
    speaker: str
    text: str
    audio: torch.Tensor


class WarmupDecayLR(LambdaLR):
    """
    Learning rate scheduler with a linear warmup and specificable decay.
    """

    def __init__(
        self, optimizer, warmup_steps: int, total_steps: int, decay_type: str = "linear"
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.decay_type = decay_type
        super().__init__(optimizer, self.lr_lambda, last_epoch=-1)

    def lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            return step / self.warmup_steps
        else:
            if self.decay_type == "linear":
                return (self.total_steps - step) / (
                    self.total_steps - self.warmup_steps
                )
            elif self.decay_type == "constant":
                return 1.0
            elif self.decay_type == "exponential":
                return 0.1 ** (
                    (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                )
            elif self.decay_type == "cosine":
                return 0.5 * (
                    1
                    + torch.cos(
                        torch.pi
                        * torch.tensor(
                            (step - self.warmup_steps)
                            / (self.total_steps - self.warmup_steps)
                        )
                    )
                )
            else:
                raise ValueError(f"Invalid decay type: {self.decay_type}")


additional_special_tokens = [
    "<|text_start|>",
    "<|text_end|>",
    "[S1]",
    "[S2]",
    "[S3]",
    "[S4]",
    "[S5]",
    "[S6]",
    "[S7]",
    "[S8]",
    "[S9]",
    "[S10]",
    "[S11]",
    "[S12]",
    "[S13]",
    "[S14]",
    "[S15]",
    "[S16]",
    "[S17]",
    "[S18]",
    "[S19]",
    "[S20]",
    "[S21]",
    "[S22]",
    "[S23]",
    "[S24]",
    "[S25]",
    "[S26]",
    "[S27]",
    "[S28]",
    "[S29]",
    "[S30]",
    "[S31]",
    "[S32]",
    "[S33]",
    "[S34]",
    "[S35]",
    "[S36]",
    "[S37]",
    "[S38]",
    "[S39]",
    "[S40]",
    "[S_PODCAST_1]",
    "[S_PODCAST_2]",
    "[S_PODCAST_3]",
    "[S_PODCAST_4]",
    "[S_PODCAST_5]",
    "[S_PODCAST_6]",
    "[S_PODCAST_7]",
    "[S_PODCAST_8]",
    "[S_PODCAST_9]",
    "[S_PODCAST_10]",
    "[S_DIALOG_1]",
    "[S_DIALOG_2]",
    "[S_DIALOG_3]",
    "[S_DIALOG_4]",
    "[S_DIALOG_5]",
    "[S_DIALOG_6]",
    "[S_DIALOG_7]",
    "[S_DIALOG_8]",
    "[S_DIALOG_9]",
    "[S_DIALOG_10]",
    "<|emotion_neutral|>",
    "<|emotion_happy|>",
    "<|emotion_sad|>",
    "<|emotion_concern|>",
    "<|emotion_confuse|>",
    "<|emotion_angry|>",
    "<|emotion_surprise|>",
    "<|emotion_disgust|>",
    "<|emotion_nervous|>",
    "<|emotion_apology|>",
    "<|emotion_understand|>",
    "<|emotion_fear|>",
    "<|emotion_comfort|>",
    "<|emotion_shy|>",
    "<|emotion_serious|>",
    "<|emotion_extra1|>",
    "<|emotion_extra2|>",
    "<|emotion_extra3|>",
    "<|emotion_extra4|>",
    "<|emotion_extra5|>",
    "<|emotion_extra6|>",
    "<|emotion_extra7|>",
    "<|emotion_extra8|>",
    "<|emotion_extra9|>",
    "<|emotion_extra10|>",
    "<|breath|>",
    "<|humph|>",
    "<|laugh_heng|>",
    "<|hissing|>",
    "<|sniff|>",
    "<|laugh_he|>",
    "<|sigh|>",
    "<|laugh|>",
    "<|laugh_ha|>",
    "<|quick_breath|>",
    "<|laugh_hei|>",
    "<|laugh_speak|>",
    "<|/laugh_speak|>",
    "<|cry|>",
    "<|choking|>",
    "<|cry_speak|>",
    "<|/cry_speak|>",
    "<|slurp|>",
    "<|clucking|>",
    "<|yawning|>",
    "<|cough|>",
    "<|smack|>",
    "<|hem|>",
    "<|stretch|>",
    "<|sneeze|>",
    "<|paralinguistic_extra1|>",
    "<|paralinguistic_extra2|>",
    "<|paralinguistic_extra3|>",
    "<|paralinguistic_extra4|>",
    "<|paralinguistic_extra5|>",
    "<|paralinguistic_extra6|>",
    "<|paralinguistic_extra7|>",
    "<|paralinguistic_extra8|>",
    "<|paralinguistic_extra10|>",
    "<|paralinguistic_extra11|>",
    "<|paralinguistic_extra12|>",
    "<|paralinguistic_extra13|>",
]


def load_custom_tokenizer(qwen2_tokenizer_path: str):
    tok = AutoTokenizer.from_pretrained(qwen2_tokenizer_path)
    special_tokens_dict = {
        "additional_special_tokens": additional_special_tokens,
    }
    tok.add_special_tokens(special_tokens_dict)
    return tok


def init_weights(model: nn.Module):
    """
    Initialize the weights of the model.
    - Xavier uniform initialization for linear layers
    - Normal initialization for embeddings
    - Xavier uniform initialization for parameters
    """

    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Parameter):
            nn.init.xavier_uniform_(m.data)

    model.apply(_init_weights)

    # Special handling for audio_head because it's nn.Parameter directly
    nn.init.xavier_uniform_(model.audio_head)

    return model


def load_model(
    configs,
    checkpoint_path: Union[str, Path] = None,
    device: Union[str, torch.device] = "cuda",
) -> Model:
    """Load model, add forward method, and move to device.

    Args:
        model_name_or_checkpoint_path: Name or path of pretrained model or checkpoint.
        device: Device to move the model to.
        decoder_loss_weight: Decoder loss weight.
    """

    model_arg = ModelArgs(
        backbone_flavor=configs["models"]["backbone_flavor"],
        decoder_flavor=configs["models"]["decoder_flavor"],
        text_vocab_size=configs["models"]["text_vocab_size"],
        audio_vocab_size=configs["models"]["audio_vocab_size"],
        audio_num_codebooks=configs["models"]["audio_num_codebooks"],
        decoder_loss_weight=configs["models"]["decoder_loss_weight"],
        use_text_loss=True,
    )
    model = Model(model_arg)

    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )["model"]
        model.load_state_dict(state_dict)
    else:
        model = init_weights(model)

    model = model.to(device=device)
    return model


def load_llm_model(
    configs,
    checkpoint_path: Union[str, Path] = None,
    device: Union[str, torch.device] = "cuda",
) -> Model:
    """Load model, add forward method, and move to device.

    Args:
        model_name_or_checkpoint_path: Name or path of pretrained model or checkpoint.
        device: Device to move the model to.
        decoder_loss_weight: Decoder loss weight.
    """

    model_arg = ModelArgs(
        backbone_flavor=configs["llm_models"]["backbone_flavor"],
        decoder_flavor=configs["llm_models"]["decoder_flavor"],
        text_vocab_size=configs["llm_models"]["text_vocab_size"],
        audio_vocab_size=configs["llm_models"]["audio_vocab_size"],
        audio_num_codebooks=configs["llm_models"]["audio_num_codebooks"],
        decoder_loss_weight=configs["llm_models"]["decoder_loss_weight"],
        use_text_loss=True,
    )
    model = Model(model_arg)

    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )["model"]
        model.load_state_dict(state_dict)
    else:
        model = init_weights(model)

    model = model.to(device=device)


    model.backbone = convert_to_hf(model.backbone)
    model.decoder = convert_to_hf(model.decoder)
    return model


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sampling_rate=22050,
):
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sampling_rate)


def get_grad_norm(model):
    total_norm = 0
    num = 0
    for name, p in model.named_parameters():
        try:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            num += 1
        except:
            print(name)
    total_norm = total_norm ** (1.0 / 2)
    total_norm = total_norm / num
    return total_norm


def read_jsonl(path):
    path = os.path.expanduser(path)
    with open(path, "r") as f:
        json_str = f.read()
    data_list = []
    for line in json_str.splitlines():
        data = json.loads(line)
        data_list.append(data)
    return data_list
