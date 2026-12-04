import requests, json
from src.llm import azure_embed, embed_model_name, get_provider
from src.chunker import chunk_files
from pathlib  import Path


INDEX_DIR = Path("data")

def index_path():
    """ONE index per embedding model: data/rules_index_<model>.json"""
    return str(INDEX_DIR / f"rules_index_{embed_model_name()}.json")

def embed_text(text):
    if get_provider()=="azure":
        return azure_embed(text)
    return _ollama_embed(text)

def _ollama_embed(text):
    try:
        response = requests.post(
            "http://localhost:11434/api/embeddings",
            json={
                "model": "nomic-embed-text",
                "prompt": text
                },
            timeout=10
        )

        response.raise_for_status()
        return response.json().get("embedding")
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Ollama is not responding, please restart and try again later.")
    except requests.exceptions.Timeout:
        raise RuntimeError("Request timed out, please try again.")
    except requests.exceptions.HTTPError:
        raise RuntimeError("Ollama rejected the request. Check that the model name is spelled correctly.")


def build_records(source_list):
    list_with_embeddings = []
    for source in source_list:
        data=dict(source)
        data["embedding"]=embed_text(source["text"])
        list_with_embeddings.append(data)
    return list_with_embeddings

def save_index(records, path ):
    with open(path, "w") as f:
        json.dump(records, f)

def load_index(path):
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
        return records


if __name__ == "__main__":
    record = build_records(chunk_files("osfi_mqr"))
    record.extend(build_records(chunk_files("cmhc_requirements")))
    save_index(record, index_path())
    record_list=load_index(index_path())
    # vector = embed_text("hello world")
    print(len(record_list))