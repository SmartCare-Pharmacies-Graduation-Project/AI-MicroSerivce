"""
SmartCare-AI entry point.

Production:   gunicorn -c gunicorn_conf.py wsgi:application      (the Docker image does this)
Development:  python wsgi.py                                      (Flask dev server, 127.0.0.1:5000)
"""
import os

from App import create_app

app = create_app()

application = app  # Gunicorn target

if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=bool(app.config.get("DEBUG")),
        use_reloader=False,   # the reloader would load the ML models twice
    )
