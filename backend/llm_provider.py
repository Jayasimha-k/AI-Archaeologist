import os
import time
import json
import hashlib
from groq import Groq

class GroqProvider:
    """
    Groq API Provider for the AI Archaeologist Scholar.
    Handles client initialization, retry logic, error handling, caching, and streaming support.
    """
    def __init__(self):
        self.model = "llama-3.1-8b-instant"
        self.client = None
        self._load_key_from_env_or_file()
        if self.api_key:
            self.client = Groq(api_key=self.api_key)
        else:
            print("WARNING: GROQ_API_KEY environment variable is not set.")

        # Load LLM cache
        os.makedirs("data", exist_ok=True)
        self.cache_file = os.path.join("data", "llm_cache.json")
        self.cache = {}
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception as e:
                print(f"Error loading LLM cache: {e}")

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving LLM cache: {e}")

    def _load_key_from_env_or_file(self):
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key and os.path.exists(".env"):
            try:
                with open(".env", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip().startswith("GROQ_API_KEY="):
                            self.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                            os.environ["GROQ_API_KEY"] = self.api_key
                            break
            except Exception as e:
                print(f"Error parsing .env file: {e}")

    def _ensure_client(self) -> bool:
        if self.client is not None:
            return True
        self._load_key_from_env_or_file()
        if self.api_key:
            try:
                self.client = Groq(api_key=self.api_key)
                return True
            except Exception as e:
                print(f"Error initializing Groq client: {e}")
                return False
        return False

    def generate(self, prompt: str, system_prompt: str = "You are an expert AI Archaeologist Scholar.", temperature: float = 0.2, max_tokens: int = 1500) -> str:
        """
        Generates a text completion with error handling, retries, and disk-based caching.
        """
        # Intercept with Cache
        key_str = f"{system_prompt}|||{prompt}|||{temperature}|||{max_tokens}"
        cache_key = hashlib.sha256(key_str.encode("utf-8")).hexdigest()

        if cache_key in self.cache:
            print(f"[Cache Hit] Returning cached response for prompt key {cache_key[:8]}...")
            return self.cache[cache_key]

        if not self._ensure_client():
            return "[Scholar Error] GROQ_API_KEY environment variable is missing or invalid. Please check your environment."

        retries = 3
        backoff = 1.0
        for attempt in range(retries):
            try:
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    model=self.model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                res = chat_completion.choices[0].message.content.strip()
                # Commit to cache
                self.cache[cache_key] = res
                self._save_cache()
                return res
            except Exception as e:
                print(f"Groq API error on attempt {attempt + 1}/{retries}: {e}")
                if attempt == retries - 1:
                    return f"[Scholar Error] Groq request failed after {retries} attempts: {str(e)}"
                time.sleep(backoff)
                backoff *= 2.0

        return "[Scholar Error] Unknown generation failure."

    def generate_stream(self, prompt: str, system_prompt: str = "You are an expert AI Archaeologist Scholar.", temperature: float = 0.2, max_tokens: int = 1500):
        """
        Yields tokens chunks as they are received from the Groq API.
        """
        if not self._ensure_client():
            yield "[Scholar Error] GROQ_API_KEY environment variable is missing or invalid."
            return

        retries = 2
        for attempt in range(retries):
            try:
                completion = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    model=self.model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True
                )
                for chunk in completion:
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as e:
                print(f"Groq Stream API error on attempt {attempt + 1}/{retries}: {e}")
                if attempt == retries - 1:
                    yield f"\n[Scholar Error during streaming]: {str(e)}"
                    return
                time.sleep(1.0)
