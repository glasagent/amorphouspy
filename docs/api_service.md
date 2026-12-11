# Web API Reference

The `amorphouspy-api` is a FastAPI-based service that provides a Model Context Protocol (MCP) interface for running oxide glass simulations with intelligent caching.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `EXECUTOR_TYPE` | Executor backend: `test`, `slurm`, `flux`, or `single` | `test` |
| `LAMMPS_MAX_CORES` | Maximum MPI cores per LAMMPS job. Set to a node's core count (slow interconnect) or your SLURM queue's per-job limit; typical values are `16`–`48`. The default `4` suits demos only. The API scales down for small systems to keep each potential's minimum atoms-per-core. | `4` |
| `SLURM_PARTITION` | SLURM partition name (slurm only) | - |
| `SLURM_RUN_TIME_MAX` | Max run time per job in seconds (slurm only) | - |
| `SLURM_MEMORY_MAX` | Max memory per job in GB (slurm only) | - |
| `AMORPHOUSPY_PROJECTS` | Directory for project/cache files and the `tasks.db` job database. Keep it on a local filesystem: the database uses SQLite's write-ahead log (WAL), which does not work over NFS. | `./projects` |
| `RECONCILE_INTERVAL` | Seconds between passes of the background reconciler, which ingests finished results from the executor cache into the job database. Job status endpoints are read-only, so statuses lag by at most this interval. `0` disables the reconciler. | `30` |
| `API_BASE_URL` | Public base URL used in visualization and result links returned by the API. Must be set for URLs to be absolute. | (empty) |
| `API_TOKEN` | Bearer token for API authentication. If not set, the API runs without authentication (a warning is logged). When set, requests must include `Authorization: Bearer <token>`. | - |


## Endpoint Reference

Complete endpoint reference created from the OpenAPI schema, as found on `/docs` of the running API.

<swagger-ui src="openapi.json" defaultModelsExpandDepth="0"/>
