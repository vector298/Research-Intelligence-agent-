"""python -m ria.pipeline.build_index"""
from ria.index.embed import model, passage_text
from ria.index.qdrant import NAME, client, rebuild
from ria.store import load_chunks

def main():
    chunks = load_chunks()
    limit = model().max_seq_length
    too_long = sum(len(model().tokenizer(passage_text(c), truncation=False)["input_ids"]) > limit for c in chunks)
    print(f"{too_long} of {len(chunks)} chunks are longer than the model's {limit} tokens and get cut")
    rebuild(chunks)
    print("points in Qdrant:", client().count(NAME).count)

if __name__ == "__main__":
    main()