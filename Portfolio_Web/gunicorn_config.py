# Gunicorn production config (v2.0 optimized)
bind = "0.0.0.0:10000"
workers = 2                    # Increased to 2 for better throughput
timeout = 180                  # Extended timeout for LLM calls
preload_app = True
worker_class = "sync"
loglevel = "info"
accesslog = "-"                # Log access to stdout
errorlog = "-"                 # Log errors to stdout
