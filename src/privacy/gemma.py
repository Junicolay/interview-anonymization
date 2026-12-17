"""Pinned, resumable Gemma generation for the MonoTED worker.

Adapted from Aggazzotti's run_local_gemma_paraphrase.run_model at eec1577.
Its CLI returns decoded strings only. The worker needs the final token to
distinguish truncation from EOS, and must persist each response immediately.
"""

from src.privacy.reference import script


def run_model(model_id, prompts, max_new_tokens, temperature, top_p, *, on_response, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    extract_messages = script("run_local_gemma_paraphrase").extract_messages
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    sample = temperature > 0
    for row in prompts:
        messages = extract_messages(row)
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=sample,
                    temperature=temperature if sample else None,
                    top_p=top_p if sample else None,
                )
            tokens = generated[0][inputs["input_ids"].shape[1] :]
            content = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            eos = model.generation_config.eos_token_id
            stops = eos if isinstance(eos, (list, tuple)) else [eos]
            capped = len(tokens) >= max_new_tokens and int(tokens[-1]) not in stops
            choice = {
                "message": {"content": content},
                "finish_reason": "length" if capped else "stop",
            }
            body = {"model": model_id, "revision": revision, "choices": [choice]}
            response = {"status_code": 200, "body": body}
        except Exception as exc:
            response = {"status_code": 500, "error": {"message": str(exc)}}
        on_response({"custom_id": row.get("custom_id", ""), "response": response})
