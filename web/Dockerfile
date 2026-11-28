# Dashboard. Build context: ./web
#   PORT            80 locally, set to 8080 by Cloud Run
#   USER_API_URL    user_app base URL      (default http://localhost:8000)
#   VISION_API_URL  vision module base URL (default http://localhost:8001)
#   ADMIN_URL       admin console link     (default http://localhost:8002/docs)
FROM nginx:1.27-alpine

ENV PORT=80
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY 40-sentinel-config.sh /docker-entrypoint.d/40-sentinel-config.sh
RUN chmod 0755 /docker-entrypoint.d/40-sentinel-config.sh
# Only the page itself; Dockerfile and the migration notes are not served.
COPY index.html globals.css theme.css /usr/share/nginx/html/

EXPOSE 80
