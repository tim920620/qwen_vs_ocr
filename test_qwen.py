import os
import argparse
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="data/images/003a8ae2ef43b901.jpg")
    parser.add_argument("--question", type=str, default="What text is shown in the image?")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--use_flash_attn", action="store_true")
    args = parser.parse_args()

    print(f"torch version: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"image exists: {os.path.exists(args.image)}")
    print(f"image path: {args.image}")
    print(f"model id: {args.model_id}")

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32

    model_kwargs = {
        "torch_dtype": dtype,
        "device_map": "auto" if device == "cuda" else None,
    }
    if device == "cuda":
        model_kwargs["attn_implementation"] = "flash_attention_2" if args.use_flash_attn else "sdpa"

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        **model_kwargs,
    )
    if device == "cpu":
        model = model.to(device)
    model.eval()

    abs_path = os.path.abspath(args.image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{abs_path}"},
                {"type": "text", "text": args.question},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    print("Qwen result:", output_text.strip())


if __name__ == "__main__":
    main()
