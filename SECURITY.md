# Security

Report suspected issues privately to the repository owner through an existing direct channel or the host’s private vulnerability reporting feature if available. Include the affected revision, reproduction conditions and expected impact. Keep any credentials or personal data out of the report.

The intended runtime is a local synthetic demo. Keep the dashboard on a trusted local machine. Use only model files created by the current trusted pipeline. Joblib deserialisation can execute code and a file digest only verifies integrity within a run. The dashboard consumes typed Parquet and JSON.

Do not commit credentials, real customer data or generated model files. The dependency installation is the only expected networked setup step. Check scripts and batch commands run with offline uv after setup.
