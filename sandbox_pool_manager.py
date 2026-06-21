import asyncio
import docker
import os
import sys
import time

class SandboxPoolManager:
    """
    Manages a concurrent, warm pool of isolated Alpine Docker containers.
    Protects against starvation by maintaining a pre-started pool via background replenishment.
    Each container is strictly locked down for security and resource constraints.
    """
    def __init__(self, capacity: int = 3, image_name: str = "alpine:latest", shared_data_dir: str = None):
        self.capacity = capacity
        self.image_name = image_name
        self.shared_data_dir = shared_data_dir
        self.client = docker.from_env()
        
        # 1. Initialize an asyncio.Queue with a fixed capacity to hold pre-started containers.
        self.queue = asyncio.Queue(maxsize=self.capacity)
        
        # Internal queue to track replenishment signals (consumed container tokens).
        self._replenish_signal = asyncio.Queue()
        
        # Background worker tasks tracking.
        self._replenish_task = None
        self._active_replenish_tasks = set()

    # Async initialization method that pre-builds and starts containers.
    async def initialize(self):
        """
        Pulls the image and pre-populates the queue with running containers so the pool is instantly full.
        """
        print(f"[Manager] Initializing pool with capacity {self.capacity}...")
        # Pull the image in a background thread to avoid blocking Python's event loop.
        try:
            await asyncio.to_thread(self.client.images.pull, self.image_name)
        except Exception as e:
            try:
                await asyncio.to_thread(self.client.images.get, self.image_name)
                print(f"[Manager] Pull failed but local image '{self.image_name}' is available. Proceeding...")
            except Exception:
                print(f"[Manager] Image '{self.image_name}' not found locally or remotely: {e}", file=sys.stderr)
                raise
        
        # Build and start the initial set of containers concurrently using asyncio.gather.
        # Wraps the blocking container creation in thread pools.
        init_tasks = [self._create_and_start_container_async() for _ in range(self.capacity)]
        containers = []
        try:
            containers = await asyncio.gather(*init_tasks)
            for container in containers:
                self.queue.put_nowait(container)
        except Exception as e:
            print(f"[Manager] Critical error during initialization: {e}", file=sys.stderr)
            # Rollback: Clean up any containers that were successfully created before failure.
            rollback_tasks = [self._cleanup_container_async(c) for c in containers if c]
            if rollback_tasks:
                await asyncio.gather(*rollback_tasks)
            raise
            
        print("[Manager] Initialization complete. Pool is now full and ready.")
        
        # Start the background replenishment worker task.
        self._replenish_task = asyncio.create_task(self.task_replenish_pool())

    def _create_and_start_container(self):
        """
        Synchronous Docker SDK actions. Must be run in a separate thread.
        Uses tail -f /dev/null to keep the warm container alive and running.
        Configured with strict security and resource limits and volume mounts.
        """
        create_kwargs = {
            "image": self.image_name,
            "command": "tail -f /dev/null",
            "detach": True,
            "mem_limit": "64m",              # 1. Limit RAM to exactly 64 Megabytes
            "nano_cpus": 100000000,          # 2. Limit CPU usage to 10% of a single core (100,000,000 nano_cpus)
            "network_mode": "none",          # 3. Disable all network access (isolated sandbox)
            "cap_drop": ["ALL"]              # 4. Drop all kernel privileges to block privilege escalation
        }
        
        # Mount the shared directory to /mnt/data inside the container if configured
        if self.shared_data_dir:
            abs_host_path = os.path.abspath(self.shared_data_dir)
            create_kwargs["volumes"] = {
                abs_host_path: {
                    "bind": "/mnt/data",
                    "mode": "rw"
                }
            }
            
        # Under the hood: POST /containers/create
        container = self.client.containers.create(**create_kwargs)
        # Under the hood: POST /containers/{id}/start
        container.start()
        return container

    # Wrap all blocking Docker SDK calls in asyncio.to_thread
    async def _create_and_start_container_async(self):
        """
        Asynchronously creates and starts a container by offloading to a thread.
        """
        return await asyncio.to_thread(self._create_and_start_container)

    # Implement an asynchronous method acquire_sandbox()
    async def acquire_sandbox(self):
        """
        Pops a container from the queue in a non-blocking manner (suspends task if empty).
        Immediately pushes a token to signal the replenisher.
        """
        container = await self.queue.get()
        # Non-blocking trigger to wake up the background replenisher task
        await self._replenish_signal.put(True)
        return container

    # Implement an asynchronous background worker task_replenish_pool()
    async def task_replenish_pool(self):
        """
        Background worker that continuously monitors the replenishment signal queue.
        Whenever a container is consumed, this task wakes up and spawns a new concurrent task
        to build and start a fresh container.
        """
        print("[Manager] Background replenishment task started.")
        try:
            while True:
                # Blocks until a token is received (meaning a container was consumed from the pool)
                await self._replenish_signal.get()
                
                # Spawn a concurrent replenishment task to prevent blocking the worker loop
                task = asyncio.create_task(self._replenish_one())
                self._active_replenish_tasks.add(task)
                task.add_done_callback(self._active_replenish_tasks.discard)
                
                self._replenish_signal.task_done()
        except asyncio.CancelledError:
            print("[Manager] Background replenishment task stopped.")

    async def _replenish_one(self):
        """
        Creates a single container and puts it in the pool.
        Implemented with strict cancellation/error handling to prevent container leaks.
        """
        container = None
        try:
            print("[Replenisher] Consumption detected! Provisioning a fresh container...")
            container = await self._create_and_start_container_async()
            # Push the container to the queue (suspends if queue reaches capacity)
            await self.queue.put(container)
            print(f"[Replenisher] Successfully replenished container: {container.short_id}")
            container = None  # Clear reference so finally block knows it was successfully queued
        except asyncio.CancelledError:
            print("[Replenisher] Replenishment task cancelled.")
            if container:
                print(f"[Replenisher] Cleaning up orphan container {container.short_id} due to cancellation...")
                await self._cleanup_container_async(container)
            raise
        except Exception as e:
            print(f"[Replenisher] Error replenishing container: {e}", file=sys.stderr)
            if container:
                await self._cleanup_container_async(container)

    # Wrap cleanup/blocking SDK methods in asyncio.to_thread
    @staticmethod
    def _cleanup_container(container):
        """
        Synchronous cleanup of a container.
        Under the hood: POST /containers/{id}/stop followed by DELETE /containers/{id}
        """
        try:
            container.stop()
            container.remove()
        except Exception as e:
            print(f"Error removing container {container.short_id}: {e}", file=sys.stderr)

    async def _cleanup_container_async(self, container):
        """
        Asynchronously stops and removes a container.
        """
        await asyncio.to_thread(self._cleanup_container, container)

    async def close(self):
        """
        Gracefully terminates background tasks and cleans up all active containers.
        """
        print("[Manager] Closing pool manager...")
        # Cancel main background replenish loop
        if self._replenish_task:
            self._replenish_task.cancel()
            
        # Cancel active individual replenishment tasks
        for task in list(self._active_replenish_tasks):
            task.cancel()
            
        if self._replenish_task or self._active_replenish_tasks:
            # Let the cancellations propagate
            await asyncio.gather(
                self._replenish_task, 
                *self._active_replenish_tasks, 
                return_exceptions=True
            )
            
        # Stop and remove all containers left in the queue
        cleanup_tasks = []
        while not self.queue.empty():
            container = self.queue.get_nowait()
            cleanup_tasks.append(self._cleanup_container_async(container))
            
        if cleanup_tasks:
            await asyncio.gather(*cleanup_tasks)
            
        print("[Manager] Pool manager closed successfully. All footprints removed.")

# Replacement simulation: test_security_limits()
async def test_security_limits():
    """
    Acquires a sandbox from the manager, forces it to run a memory-bomb command,
    and inspects the exit code and OOM status to verify resource constraint enforcement.
    """
    # Create manager with 1 pre-started container for isolated verification
    manager = SandboxPoolManager(capacity=1)
    await manager.initialize()
    
    print("\n" + "="*50)
    print("TESTING SECURITY & RESOURCE LIMITS")
    print("="*50)
    
    # Acquire a warm sandbox
    container = await manager.acquire_sandbox()
    print(f"[Test] Acquired warm container: {container.short_id}")
    
    try:
        # Memory-bomb command using awk in-memory allocation.
        # This will quickly consume RAM in an infinite loop, exceeding the 64MB container limit.
        bomb_cmd = "awk 'BEGIN { while(1) a[i++] = \"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\" }'"
        print(f"[Test] Running memory bomb command: {bomb_cmd}")
        
        def run_bomb():
            # Exec runs blocking call under the hood. Returns (exit_code, output)
            return container.exec_run(bomb_cmd)
            
        start_time = time.time()
        result = await asyncio.to_thread(run_bomb)
        duration = time.time() - start_time
        
        print(f"[Test] Memory bomb process terminated in {duration:.4f} seconds.")
        print(f"[Test] Command Exec Exit Code: {result.exit_code}")
        
        # Under the hood: GET /containers/{id}/json
        # Reload the container object state from the daemon to fetch the latest attributes
        await asyncio.to_thread(container.reload)
        
        # Check if the container's OOMKilled state was flag-triggered.
        # When any process in the container triggers OOM, Docker daemon records this in the state.
        oom_killed = container.attrs['State'].get('OOMKilled', False)
        container_exit_code = container.attrs['State'].get('ExitCode', 0)
        
        print(f"[Test] Container OOMKilled flag from Docker daemon: {oom_killed}")
        print(f"[Test] Container Overall Exit Code: {container_exit_code}")
        
        # Explanation of Exit Code 137:
        # Exit code 137 is 128 + 9 (SIGKILL). This is a standard Unix exit code indicating
        # that the process was force-terminated by the operating system kernel's Out-Of-Memory Killer
        # when the memory limits defined on the container cgroup were exceeded.
        if result.exit_code == 137 or oom_killed:
            print("\n[SUCCESS] Memory limit test passed!")
            print("  => Process terminated with Exit Code 137 (SIGKILL by Linux kernel OOM-Killer).")
            print("  => Confirms our mem_limit constraint (64MB) successfully protected the host machine.")
        else:
            print("\n[FAILURE] The process completed or exited without triggering OOM limits.")
            
    finally:
        # Cleanup the container
        print(f"[Test] Stopping and removing container {container.short_id}...")
        await manager._cleanup_container_async(container)
        print("[Test] Cleanup complete.")
        await manager.close()

if __name__ == "__main__":
    asyncio.run(test_security_limits())
