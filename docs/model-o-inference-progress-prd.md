# ModelO progress and cancellation

Draft. The call traces distinguish the current code from the proposed changes.

Show completed and total ModelO patches in Slicer and SlicerWeb as inference runs. Keep the existing execution backend and native MONAI Label final response. Cancellation is required.

## Requirements

| Requirement | Behavior |
| --- | --- |
| Progress | Push the existing patch counter through SSE after each partition completes. Display counts such as "37 / 120". |
| Phases | Show preparation, patch processing, finalization and import. Mark completion after importing the segmentation. |
| Cancellation | Stop the current execution, finish cleanup and confirm cancellation. Prevent result import once the user requests cancellation. |
| Access | Associate inference, SSE and cancellation with the same authenticated request. Isolate concurrent requests. |
| Result handling | Preserve session reuse, geometry checks, provenance, native response cleanup and import of the final result once. |
| Responsiveness | Keep controls responsive and prevent slow SSE consumers from delaying inference. |
| Discard | Scene closure or discard suppresses subsequent UI updates and result import. |
| Compatibility | Keep request activity feedback when a model does not support progress or the SSE connection is unavailable. |

No additional worker backend, queue or job service is needed. Segmentation previews and polling are outside this design.

## Current call trace

The desktop client uses `run_inference` and `MonaiClient.infer`. SlicerWeb uses `BrowserSession.infer` and `BrowserClient.infer`. Both reach the same native inference route.

```mermaid
flowchart TB
    C["TaskController.infer"] --> D["Desktop: run_inference"]
    C --> B["BrowserSession.infer"]
    D --> H["Native inference POST"]
    B --> H
    H --> L["LabelInferTask.__call__"]
    L --> S["InferenceService.infer"]
    S --> P["Process: prepare and executor.run"]
    P --> M["models.model_o.main"]
    S --> I["Direct: ModelOWorkflow.infer"]
    M --> R["predict_model_o"]
    I --> R
    R --> N["_PatchRun.merge"]
```

[`_PatchRun.merge`](../deployment/inference/src/model_o_inference/runtime.py) already increments the counter and creates [`PatchProgress`](../deployment/inference/src/model_o_inference/preview.py). Neither ModelO entry point currently attaches its observer. The process executor discards stdout. The client already has a progress callback and UI dispatch path, but its progress type carries only transfer measurements.

The current `TaskController.cancel` suppresses result delivery. Server-side cancellation still needs to be connected to execution.

## Proposed task lifecycle

One task owns a temporary request context containing its latest count and cancellation control. A request identity connects the native inference call, SSE subscription and cancellation action. Image sessions continue to identify uploaded CTs.

Register the progress channel at task start, connect SSE and start inference. Close SSE and release the context when execution and cleanup finish. The native response supplies the final result or error.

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

Show "Cancelling" until execution and cleanup finish. Report cancellation failure if stopping cannot be confirmed. Direct execution checks cancellation at patch boundaries; process execution uses the existing stop-and-wait path. Existing container adapters must stop their workloads through their own lifecycle controls.

## Setup and maintained code

| Location | Change |
| --- | --- |
| `model_o_inference/runtime.py` and `preview.py` | Reuse the counter and expose a count-only callback. Remove the unused segmentation-preview argument. |
| `monai_service/models/model_o.py` | Attach the callback in direct execution. Enable structured progress output for service-launched processes. |
| `monai_service/adapters/execution.py` | Read progress from the existing subprocess stdout within the executor. Direct execution uses the callback without this bridge. Connect cancellation to the current stop and cleanup functions. |
| `monai_service/application.py` and the API adapter | Own the temporary request context, authenticated SSE subscription and cancellation action. Preserve native result handling. |
| `monai/client.py` and `browser.py` | Consume SSE concurrently with inference and close the subscription when the request settles. Send cancellation explicitly. |
| `monai/progress.py`, `tasks.py` and `ui/feedback.py` | Add patch counts to typed progress and render them through the existing UI dispatch path. |

Use these libraries for the transport boundaries:

| Boundary | Library |
| --- | --- |
| Existing process stdout | [jsonlines](https://jsonlines.readthedocs.io/en/latest/) for reading and writing count records, with existing Pydantic validation. Keep diagnostics on stderr and final metadata in its existing file. |
| SSE response | [FastAPI EventSourceResponse](https://fastapi.tiangolo.com/tutorial/server-sent-events/) for serialization and keep-alives. |
| Desktop SSE transport | [HTTPX-SSE](https://github.com/florimondmanca/httpx-sse) within the existing desktop client. |
| SlicerWeb SSE transport | A streaming method on the existing `BrowserClient`, using Fetch and [eventsource-parser](https://github.com/rexxars/eventsource-parser). |

Browsers provide native [EventSource](https://html.spec.whatwg.org/multipage/server-sent-events.html#the-eventsource-interface), including SSE parsing and reconnection. Its constructor does not accept custom headers. The current browser client uses a bearer Authorization header, so this design uses Fetch for the authenticated stream.

The application maintains the callback adapter, request lifetime, cancellation wiring and UI count handling. The libraries handle JSON Lines and SSE framing. Progress consumers retain the latest count. Final results keep their current ownership and cleanup.

## Implementation and acceptance

1. Connect the callback through the existing process boundary. Test exact counts, delivery before process completion and unchanged inference output.
2. Add task-scoped SSE and cancellation. Use a held inference to verify start, updates, disconnect, reconnection and close. Check authorization, concurrent request isolation, actual workload termination, cleanup and cancellation racing with completion.
3. Connect both clients to the existing feedback view. Verify counts, responsive controls, cancellation, result import and discarded results in packaged stable Slicer, nightly Slicer and SlicerWeb. Use Playwright for browser interactions.

Use explicit test events to establish ordering. Include the deployment proxy in SSE acceptance. Run the full client/session suite and affected service checks when implementing these changes.
