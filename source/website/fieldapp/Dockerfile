# Same steps as build.sh. Not tested.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npx ng build --configuration production

FROM maven:3.9-eclipse-temurin-21 AS api
WORKDIR /api
COPY backend/pom.xml ./
RUN mvn -q -B dependency:go-offline
COPY backend/src ./src
COPY --from=web /web/dist/frontend/browser/ ./src/main/resources/static/
RUN mvn -q -B -DskipTests package

FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=api /api/target/screening-api-0.1.0.jar app.jar
# mount the ranking files here: docker run -v "$PWD/data:/data:ro" -p 8080:8080 <image>
ENV RANKING_DIR=/data
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
