import docker
import sys

def main():
    try:
        # Initialize the Docker client from environment variables.
        # Under the hood: The SDK reads environment variables (like DOCKER_HOST, DOCKER_TLS_VERIFY, and DOCKER_CERT_PATH)
        # and establishes an HTTP session (typically over a Unix socket at `/var/run/docker.sock` on Unix/macOS,
        # or a named pipe on Windows) to communicate with the Docker daemon API.
        print("Connecting to the local Docker daemon...")
        client = docker.from_env()
        
        # Define the image we want to run.
        image_name = "alpine:latest"
        
        # Pull the image to ensure it is available locally.
        # Under the hood: Sends a POST request to the `/images/create` endpoint of the Docker Remote API.
        # If the image is not already present in the local cache, the Docker daemon contacts the configured registry
        # (Docker Hub by default), downloads the manifest, pulls all the content layers, and registers the image.
        print(f"Pulling image '{image_name}' (if not already cached locally)...")
        client.images.pull(image_name)
        
        # 1. Create a container.
        # Under the hood: Sends a POST request to `/containers/create`.
        # This allocates a filesystem writeable layer (container layer) on top of the read-only image layers,
        # sets up namespaces (network, PID, mount, etc.), allocates cgroups for resource constraints, and persists 
        # the container configuration metadata on disk. The container process itself is not yet started.
        print("Step 1: Creating container...")
        container = client.containers.create(
            image=image_name,
            command="echo 'Sandbox Initialized'",
            detach=True  # Create it to be run asynchronously/managed programmatically
        )
        print(f"Container created with short ID: {container.short_id}")
        
        # 2. Start the container.
        # Under the hood: Sends a POST request to `/containers/{id}/start`.
        # The daemon initializes the container's networking interfaces (bridges/IPs), mounts the union filesystem,
        # and executes the entrypoint/command as PID 1 inside the container namespaces.
        print("Step 2: Starting container...")
        container.start()
        
        # Wait for the container's primary process to finish execution.
        # Under the hood: Sends a POST request to `/containers/{id}/wait`. This holds the HTTP connection open (blocks)
        # until the container exits, then returns a JSON object containing the exit code and any error message.
        print("Waiting for container execution to complete...")
        result = container.wait()
        exit_code = result.get('StatusCode', 0)
        print(f"Container exited with status code: {exit_code}")
        
        # 3. Read the exact stdout logs.
        # Under the hood: Sends a GET request to `/containers/{id}/logs`.
        # The Docker daemon retrieves logs from the container's local json-file (or configured log driver) database.
        # The SDK demultiplexes the raw stream (which tags stdout and stderr headers separately) and returns a clean byte string.
        print("\nStep 3: Reading stdout/stderr logs:")
        logs = container.logs(stdout=True, stderr=True)
        # Decode the byte stream to a UTF-8 string and print
        print("-" * 40)
        print(logs.decode('utf-8').strip())
        print("-" * 40 + "\n")
        
        # 4. Stop and delete the container.
        # Under the hood:
        # - Stop: Sends a POST request to `/containers/{id}/stop`. It sends a SIGTERM signal to PID 1 inside the container,
        #   waits for a grace period (default 10s), and sends a SIGKILL if the process hasn't exited. (Since this simple command
        #   already exited, this is a no-op safety call).
        # - Remove: Sends a DELETE request to `/containers/{id}`. The daemon unmounts and completely deletes the writable
        #   filesystem layer, release network interfaces, frees metadata files, and removes all trace of the container.
        print("Step 4: Stopping container...")
        container.stop()
        
        print("Step 4: Deleting container...")
        container.remove()
        print("Container successfully deleted. No footprint left on host machine.")
        
    except docker.errors.DockerException as e:
        print(f"Docker SDK/API Error: {e}", file=sys.stderr)
        print("Please ensure that the Docker Daemon is running on your machine.", file=sys.stderr)
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
