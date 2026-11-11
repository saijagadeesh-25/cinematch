# CineMatch documentation

| Document | Contents |
|---|---|
| [Architecture](architecture.md) | system, pipeline, request, retraining and model-lifecycle diagrams, each with an explanation of every block; deployment view |
| [High-level design](hld.md) | goal, scope, requirements, design decisions and trade-offs, results, limitations and future work |
| [Low-level design](lld.md) | modules, stage inputs and outputs, data formats, model maths, every endpoint with its inputs, outputs and errors, metrics and alerts, canary algorithm, encryption formats, configuration |
| [Test plan](test_plan.md) | test levels, what is tested per area, test data, entry / exit criteria, risks |
| [Test cases](test_cases.md) | 101 numbered test cases: requirement, input, expected result, the test that runs it, result |
| [Test report](test_report.md) | CI results, tests per area, gates and canary decisions on real data, the latency investigation, defects found and fixed |
| [User manual](user_manual.md) | for people using the app: step by step with screenshots, privacy, problems and questions |
| [Operations guide](operations_guide.md) | for the person running the system: setup, services, Airflow, everyday commands, troubleshooting |

The main [README](../README.md) is the quick reference for each build phase.
