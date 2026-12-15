import "@testing-library/jest-dom/vitest";

import { cleanup, configure } from "@testing-library/react";
import { afterEach } from "vitest";

// Vitest globals are off, so Testing Library cannot register its own cleanup.
afterEach(cleanup);

// findBy*/waitFor give up after 1 s by default, which a busy machine can exceed (seen with every core in use).
// 5 s costs nothing when a test passes; it only delays a real failure.
configure({ asyncUtilTimeout: 5_000 });
