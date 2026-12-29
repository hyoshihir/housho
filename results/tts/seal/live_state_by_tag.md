# Development-pool tasks listed as possibly live-state dependent (by tag; a list only)

A LIST ONLY (no comparison set is defined by it): development-pool tasks whose metadata tags suggest that their verification may need live state of the agent's container (a running service, virtual machine, listening port), which a filesystem snapshot does not carry. Rule written before use (2026-12-29) and not tuned to any result: a task is listed when one of its tags or its category contains one of KEYWORDS as a word part, or its image declares a start command. Reads task.toml metadata and the CMD / ENTRYPOINT lines of environment/Dockerfile of the 87 development-pool tasks (benchmarks/experience/training_set.json) only; no task text, no tests, no solutions. Tags can miss a task.

Keywords: server, service, daemon, qemu, vnc, virtualization, network, networking, port, database, db, web, http, api, email, mail, ssh, nginx, apache, redis, postgres, mysql, sqlite-server, docker, kubernetes, cron, systemd, socket, proxy.

Listed: 8 of 87 development-pool tasks.

| Task | Part of the pool | Matching category / tags | Image start command |
|---|---|---|---|
| nginx-request-logging | train | web-server | - |
| bn-fit-modify | train | bayesian-network | - |
| mailman | pilot | email-server | - |
| install-windows-3.11 | pilot | qemu, virtualization, vnc | CMD |
| extract-moves-from-video | ladder | web | - |
| git-multibranch | ladder | web | - |
| configure-git-webserver | ladder | web | - |
| hf-model-inference | ladder | api | - |
