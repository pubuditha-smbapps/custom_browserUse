import os
import sys
import asyncio
import json
import logging
import time
from typing import Any

os.environ['BROWSER_USE_LOGGING_LEVEL'] = 'critical'
os.environ['BROWSER_USE_SETUP_LOGGING'] = 'false'

from browser_use.mcp.server import BrowserUseServer
from browser_use import Agent
from browser_use.browser import BrowserProfile
from browser_use.config import get_default_llm, get_default_profile

logger = logging.getLogger(__name__)

class CustomBrowserUseServer(BrowserUseServer):
    def __init__(self, session_timeout_minutes: int = 10):
        super().__init__(session_timeout_minutes=session_timeout_minutes)
        # Eagerly initialize self.llm with the correct provider (Gemini/VertexAI).
        # The parent only sets self.llm when OPENAI_API_KEY is present, so parallel
        # workers whose browser startup times out would otherwise have self.llm=None
        # forever, causing browser_extract_content to fail for every request.
        self._init_llm()

    def _init_llm(self) -> None:
        """Initialize self.llm with the configured Google provider at server startup."""
        llm_config = get_default_llm(self.config)
        provider = os.getenv('BROWSER_USE_LLM_PROVIDER', 'google-genai').lower()
        llm_model = llm_config.get('model', 'gemini-2.5-flash')
        temperature = llm_config.get('temperature', 0.7)
        retries = int(os.getenv('BROWSER_USE_LLM_MAX_RETRIES', '7'))

        if provider == 'google-vertexai':
            from browser_use.llm import ChatGoogle
            project_id = os.getenv('GCP_PROJECT_ID')
            self.llm = ChatGoogle(
                model=llm_model,
                temperature=temperature,
                project=project_id,
                vertexai=True,
                max_retries=retries,
            )
        else:
            # Default: google-genai
            from browser_use.llm import ChatGoogle
            api_key = os.getenv('BROWSER_USE_GOOGLE_API_KEY')
            if api_key == 'your-openai-api-key-here':
                api_key = None
                
            if api_key:
                logger.info(f"VERIFICATION (Init): Using API Key starting with {api_key[:15]}...")
                print(f"VERIFICATION (Init): Using API Key starting with {api_key[:15]}...", flush=True)

            if not api_key:
                logger.error("No Google API key found — extract_content will fail")
                return
            self.llm = ChatGoogle(
                model=llm_model,
                temperature=temperature,
                api_key=api_key,
                max_retries=retries,
            )
        logger.debug(f"LLM initialized: provider={provider}, model={llm_model}")

    async def _retry_with_browser_use_agent(
        self,
        task: str,
        max_steps: int = 100,
        model: str | None = None,
        allowed_domains: list[str] | None = None,
        use_vision: bool = True,
        sensitive_data: dict[str, str | dict[str, str]] | None = None,
    ) -> str:
        logger.debug(f'Running custom agent task: {task}')

        llm_config = get_default_llm(self.config)
        
        # Determine LLM Provider from the BROWSER_USE_LLM_PROVIDER env variable
        # Defaults to 'google-genai' if not set
        provider = os.getenv('BROWSER_USE_LLM_PROVIDER', 'google-genai').lower()
        
        llm_model = model or llm_config.get('model', 'gemini-2.5-flash')
        temperature = llm_config.get('temperature', 0.7)

        if provider == 'google-vertexai':
            from browser_use.llm import ChatGoogle
            
            # Google Cloud auth uses GOOGLE_APPLICATION_CREDENTIALS automatically
            # or runs with gcloud auth application-default
            project_id = os.getenv('GCP_PROJECT_ID')
            llm = ChatGoogle(
                model=llm_model,
                temperature=temperature,
                project=project_id,
                vertexai=True,
                max_retries=2
            )
        else:
            from browser_use.llm import ChatGoogle
                
            api_key = os.getenv('BROWSER_USE_GOOGLE_API_KEY') 
            if api_key == 'your-openai-api-key-here':
                api_key = None
                
            if api_key:
                logger.info(f"VERIFICATION (Agent): Using API Key starting with {api_key[:15]}...")
                print(f"VERIFICATION (Agent): Using API Key starting with {api_key[:15]}...", flush=True)
                
            if not api_key:
                return 'Error: BROWSER_USE_GOOGLE_API_KEY or GOOGLE_API_KEY not set in config or environment for google-genai provider'
                
            llm = ChatGoogle(
                model=llm_model,
                temperature=temperature,
                api_key=api_key,
                max_retries=2
            )

        # Get profile config and merge with tool parameters
        profile_config = get_default_profile(self.config)

        if allowed_domains:
            profile_config['allowed_domains'] = allowed_domains

        profile = BrowserProfile(**profile_config)

        agent = Agent(
            task=task,
            llm=llm,
            browser_profile=profile,
            use_vision=use_vision,
            sensitive_data=sensitive_data,
            demo_mode=os.getenv('BROWSER_USE_DEMO_MODE', 'false').lower() == 'true',
        )

        try:
            history = await agent.run(max_steps=max_steps)

            results = []
            results.append(f'Task completed in {len(history.history)} steps')
            results.append(f'Success: {history.is_successful()}')

            final_result = history.final_result()
            if final_result:
                results.append(f'\nFinal result:\n{final_result}')

            errors = history.errors()
            if errors:
                results.append(f'\nErrors encountered:\n{json.dumps(errors, indent=2)}')

            urls = history.urls()
            if urls:
                valid_urls = [str(url) for url in urls if url is not None]
                if valid_urls:
                    results.append(f'\nURLs visited: {", ".join(valid_urls)}')

            return '\n'.join(results)

        except Exception as e:
            logger.error(f'Agent task failed: {e}', exc_info=True)
            return f'Agent task failed: {str(e)}'
        finally:
            await agent.close()

async def main(session_timeout_minutes: int = 10):
    try:
        import mcp
    except ImportError:
        print('MCP SDK is required. Install with: pip install mcp', file=sys.stderr)
        sys.exit(1)

    server = CustomBrowserUseServer(session_timeout_minutes=session_timeout_minutes)
    
    # We skip telemetry in our custom wrapper to avoid importing internals unnecessarily
    try:
        await server.run()
    finally:
        pass

if __name__ == '__main__':
    asyncio.run(main())
