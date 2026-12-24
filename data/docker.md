# Docker Fundamentals

Docker is a platform for building, packaging, and running applications inside lightweight, isolated containers. Unlike virtual machines, containers share the host operating system kernel, which makes them start in milliseconds and use far less memory.

## Images and Dockerfiles
A Docker image is a read-only template containing the application code, runtime, libraries, and configuration needed to run a service. Images are built in layers from a Dockerfile, where each instruction (such as FROM, COPY, or RUN) creates a cached layer. Ordering frequently changing instructions like COPY near the bottom speeds up rebuilds.

## Containers and Volumes
A container is a runnable instance of a Docker image. Because a container's writable filesystem is ephemeral and lost when the container is removed, Docker Volumes are used to persist data such as databases or user uploads outside the container lifecycle.

## Networking and Docker Compose
Docker provides bridge networks so containers on the same host can communicate by container name instead of hardcoded IP addresses. Docker Compose lets developers define and run multi-container applications (for example, a web backend, a PostgreSQL database, and Redis) using a single YAML file and one command: docker compose up.