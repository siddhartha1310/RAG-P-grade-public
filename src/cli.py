import os
import sys
import logging

# Silence verbose AI model output before imports
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Redirect stdout temporarily to silence the initial "Loading weights" printouts
# from sentence-transformers and transformers
class SilenceOutput:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr

with SilenceOutput():
    try:
        import transformers
        transformers.logging.set_verbosity_error()
    except ImportError:
        pass
    
    from src.cli_handler import handle_ingest, handle_query, get_help

def run_interactive():
    """Run the CLI with prompt_toolkit features."""
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.styles import Style
        
        style = Style.from_dict({'prompt': '#00ff00 bold'})
        completer = WordCompleter(['/ingest', '/query', '/exit', '/help'], ignore_case=True)
        session = PromptSession(completer=completer, style=style)
        
        print("Welcome to RAG-P-grade CLI (Interactive Mode)")
        print("Type /help for commands.")
        
        while True:
            text = session.prompt('ragpgrade > ').strip()
            if not text: continue
            if text == '/exit': break
            process_command(text)
            
    except (ImportError, Exception):
        run_fallback()

def run_fallback():
    """Basic input loop for non-interactive or incompatible terminals."""
    print("Welcome to RAG-P-grade CLI (Basic Mode)")
    while True:
        try:
            text = input('ragpgrade > ').strip()
            if not text: continue
            if text == '/exit': 
                print("Goodbye!")
                break
            process_command(text)
        except EOFError:
            break

def process_command(text):
    """Routes commands to the handler."""
    if text == '/help':
        print(get_help())
    elif text.startswith('/ingest'):
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            print("Usage: /ingest [path]")
        else:
            print(handle_ingest(parts[1]))
    elif text.startswith('/query'):
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            print("Usage: /query [question]")
        else:
            print(f"\nAnswer:\n{handle_query(parts[1])}\n")
    else:
        # Default to query
        print(f"\nAnswer:\n{handle_query(text)}\n")

def main():
    # If stdin is not a TTY, use fallback mode immediately
    if not sys.stdin.isatty():
        run_fallback()
    else:
        run_interactive()

if __name__ == "__main__":
    main()
