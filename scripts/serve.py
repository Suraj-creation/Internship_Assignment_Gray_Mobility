"""
API Server Script — Launch the FastAPI monitoring service.

Usage:
    python scripts/serve.py [--port 8000] [--host 0.0.0.0]
"""

import argparse
import sys
import os
import uvicorn

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    parser = argparse.ArgumentParser(description="Start the monitoring API service")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to serve on")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Host to bind to")
    parser.add_argument("--reload", action="store_true",
                        help="Enable auto-reload for development")
    args = parser.parse_args()

    print(f"Starting Smart Ambulance Monitoring API on {args.host}:{args.port}")
    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
