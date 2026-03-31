import ollama
import os
import time
import sys

def init_model():
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    client = ollama.Client(host=host)
    model_name = "llama3.2:1b"

    print(f"Connecting to Ollama at {host}...")
    
    # Wait for Ollama to be ready
    max_retries = 10
    for i in range(max_retries):
        try:
            client.list()
            print("Ollama is ready.")
            break
        except Exception:
            if i == max_retries - 1:
                print("Error: Could not connect to Ollama.")
                sys.exit(1)
            print(f"Waiting for Ollama... (Attempt {i+1}/{max_retries})")
            time.sleep(5)

    # Check if model exists
    try:
        models_resp = client.list()
        print(f"DEBUG: Models Response: {models_resp}")
        models = models_resp.get('models', [])
        # In newer versions of ollama-python, the model might be an object or a dict
        model_exists = False
        for m in models:
            # Handle both object and dict formats
            name = m.model if hasattr(m, 'model') else m.get('model', m.get('name', ''))
            if name.startswith(model_name):
                model_exists = True
                break
        
        if not model_exists:
            print(f"Model {model_name} not found. Pulling now (this may take a few minutes)...")
            client.pull(model_name)
            print(f"Successfully pulled {model_name}.")
        else:
            print(f"Model {model_name} is already available.")
            
    except Exception as e:
        print(f"Error during model initialization: {e}")
        sys.exit(1)

if __name__ == "__main__":
    init_model()
