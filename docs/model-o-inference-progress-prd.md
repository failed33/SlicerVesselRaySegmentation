# ModelO progress and cancellation

Show completed and total ModelO patches in Slicer and SlicerWeb as inference runs. Keep the existing execution backend and native MONAI Label final response. Cancellation is required.

## Requirements

| Requirement | Behavior |
| --- | --- |
| Progress | Push the existing patch counter through SSE after each partition completes. Display counts such as "37 / 120". |
| Phases | Show input preparation, patch processing, receiving and import. Mark completion after importing the segmentation. |
| Cancellation | Stop the current execution, finish cleanup and confirm cancellation. Prevent result import once the user requests cancellation. |
| Access | Associate inference, SSE and cancellation with the same authenticated request. Isolate concurrent requests. |
| Result handling | Preserve session reuse, geometry checks, provenance, native response cleanup and import of the final result once. |
| Responsiveness | Keep controls responsive and prevent slow SSE consumers from delaying inference. |
| Discard | Scene closure or discard suppresses subsequent UI updates and result import. |
| Compatibility | Keep request activity feedback when a model does not support progress or the SSE connection is unavailable. |

No additional worker backend, queue or job service is needed. Segmentation previews and polling are outside this design.

## Inference call trace

The desktop client uses `VolumeSession.infer` and `MonaiClient.infer`. SlicerWeb uses `BrowserSession.infer` and `BrowserClient.infer`. Both reach the same native inference route.

```mermaid
flowchart TB
    C["TaskController.infer"] --> D["VolumeSession.infer"]
    C --> B["BrowserSession.infer"]
    D --> H["Native inference POST"]
    B --> H
    H --> L["LabelInferTask.__call__"]
    L --> S["InferenceService.infer"]
    S --> P["Process: prepare and executor.run"]
    P --> M["models.model_o.main"]
    S --> I["Direct: RayPatchWorkflow.infer"]
    M --> R["predict_model_o"]
    I --> R
    R --> N["_ProgressReporter.advance"]
```

[`_ProgressReporter.advance`](../packages/vessel-inference/src/ray_patch_inference/driver.py) increments the counter and creates [`PatchProgress`](../packages/vessel-inference/src/ray_patch_inference/progress.py). Direct execution uses its callback. Service-launched processes emit count records on stdout; the existing executor forwards them while it waits for execution.

## Task lifecycle

One task owns a temporary request context containing its latest count and cancellation control. A request identity connects the native inference call, SSE subscription and cancellation action. Image sessions continue to identify uploaded CTs.

Connecting SSE registers the request context. Start native inference with the same request identity. Close SSE and release the context when execution and cleanup finish. The native response supplies the final result or error.

```mermaid
sequenceDiagram
    participant C as Client controller
    participant A as API and service
    participant E as Existing executor
    participant M as ModelO

    C->>A: Register and connect task SSE
    A-->>C: SSE connected
    C-)A: Native inference POST for the same request
    A->>E: Run existing invocation
    E->>M: Start existing model process
    loop Each completed patch
        M-->>E: Structured completed and total counts
        E-->>A: Typed PatchProgress
        A-->>C: SSE progress
        C->>C: Render counts
    end
    M-->>E: Final mask and metadata files
    E-->>A: Execution complete
    A-->>C: Native final response
    A-->>C: Close SSE
    C->>C: Validate and import result
```

This trace shows process execution. Direct execution delivers the same counter through the callback.

A failed or disconnected SSE subscription leaves inference running. Reconnection observes the same active request and its latest count. An execution failure closes SSE and returns the native HTTP error. Local receiving and import phases take precedence over late progress updates. Native response loss retains the existing unknown-outcome behavior. SSE keep-alives indicate connection activity.

## Cancellation call trace

```mermaid
sequenceDiagram
    participant C as Client controller
    participant A as API and service
    participant E as Existing execution

    C->>A: Cancel this request
    C->>C: Suppress result import
    A->>E: Request stop
    E->>E: Stop and wait for execution
    E-->>A: Execution stopped
    A->>A: Finish request cleanup
    A-->>C: Cancellation confirmed
    A-->>C: Native inference ends as cancelled
    A-->>C: Close SSE
```

Show "Cancelling" until execution and cleanup finish. Report cancellation failure if stopping cannot be confirmed. Inference runs in an AnyIO worker thread inside the request's cancel scope. Direct execution checks cancellation at patch boundaries; process, Docker and Kubernetes execution check it while polling for completion, then stop the workload through their existing cleanup paths.

## Setup and maintained code

| Responsibility | Owner |
| --- | --- |
| Controls and feedback | `WorkflowPanel` and `RequestFeedback` |
| Scene capture, source validation and import | `VesselRaySegmentationLogic` |
| Request delivery and cancellation | `TaskController` |
| Upload-session lifetime | `VolumeSession` and `BrowserSession` |
| Shared request/response data and wire decoding | `monai/contracts.py`; submitted requests and results in `monai/images.py` |
| Native HTTP and SSE operations | `MonaiClient` and `BrowserClient` |
| Authenticated registration and response lifetime | FastAPI dependencies and the native route adapter |
| Execution cancellation and counts | AnyIO cancel scopes, `label_inference.control` and the existing executors |

| Location | Change |
| --- | --- |
| `model_o_inference/runtime.py` and `preview.py` | Reuse the counter and expose a count-only callback. Remove the unused segmentation-preview argument. |
| `monai_service/models/ray_patch.py` | Attach the callback in direct execution. Enable structured progress output for service-launched processes. |
| `monai_service/adapters/execution.py` | Read progress from the existing subprocess stdout within the executor. Direct execution uses the callback without this bridge. Poll for cancellation while waiting and stop through the current cleanup functions. |
| `monai_service/application.py` and the API adapter | Own the temporary request context, authenticated SSE subscription and cancellation action. Preserve native result handling. |
| `monai/client.py` and `monai/browser.py` | Consume SSE concurrently with inference and close the subscription when the request settles. Send cancellation explicitly. |
| `monai/progress.py`, `tasks.py` and `ui/feedback.py` | Add patch counts to typed progress and render them through the existing UI dispatch path. |

Use these libraries for the transport boundaries:

| Boundary | Library |
| --- | --- |
| Existing process stdout | [jsonlines](https://jsonlines.readthedocs.io/en/latest/) for reading and writing count records, with existing Pydantic validation. Keep diagnostics on stderr and final metadata in its existing file. |
| SSE response | [FastAPI EventSourceResponse](https://fastapi.tiangolo.com/tutorial/server-sent-events/) for serialization and keep-alives. |
| Desktop SSE transport | [HTTPX-SSE](https://github.com/florimondmanca/httpx-sse) within the existing desktop client. |
| SlicerWeb SSE transport | [EventSource](https://github.com/EventSource/eventsource), bundled with its licenses and loaded by `BrowserClient`. Its custom Fetch hook supplies bearer authentication. |

The application maintains the callback adapter, request lifetime, cancellation wiring and UI count handling. The libraries handle JSON Lines and SSE framing. Progress consumers retain the latest count. Final results keep their current ownership and cleanup.

The request context lives in one API process. SSE, inference and cancellation for a request must reach that process. The supplied launcher uses one process. Model discovery advertises progress and cancellation independently; Kubernetes supports cancellation without patch counts.

## Acceptance

1. Verify exact counts, delivery before process completion and unchanged inference output at the callback and executor boundaries.
2. Hold inference to verify SSE start, updates, disconnect, reconnection and close. Check authorization, request isolation, actual workload termination, cleanup and cancellation racing with completion.
3. Verify counts, responsive controls, cancellation, result import and discarded results in packaged stable Slicer, nightly Slicer and SlicerWeb. Use Playwright for browser interactions.

Use explicit test events to establish ordering. Run the full client/session suite and affected service checks. Deployed acceptance must also cover the deployment proxy.
