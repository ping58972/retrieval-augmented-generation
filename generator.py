"""Generate answers with FLAN-T5 in an isolated PyTorch process."""
import argparse
import json
import sys

MODEL_ID = "google/flan-t5-small"
MODEL_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"


class LocalGenerator:
    def __init__(self, local_files_only=False):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(2)
        self.torch = torch
        settings = {"revision": MODEL_REVISION, "local_files_only": local_files_only}
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **settings)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_ID, use_safetensors=True, **settings
        ).eval()

    def answer(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if inputs.input_ids.shape[1] > 512:
            raise ValueError("Prompt exceeds the benchmark's 512-token context budget")
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=28, do_sample=False)
        return self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prompts = json.load(sys.stdin)
    generator = LocalGenerator(local_files_only=args.offline)
    json.dump([generator.answer(prompt) for prompt in prompts], sys.stdout)


if __name__ == "__main__":
    main()
