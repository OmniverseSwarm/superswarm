import { Suspense } from "react";

import SwarmReplay from "@/components/SwarmReplay";

async function Replay({ params }: { params: PageProps<"/projects/[id]">["params"] }) {
  const { id } = await params;
  return <SwarmReplay id={id} />;
}

export default function ProjectPage({ params }: PageProps<"/projects/[id]">) {
  return (
    <Suspense
      fallback={
        <main className="grid min-h-screen place-items-center bg-white text-sm text-[#717171]">
          Loading swarm…
        </main>
      }
    >
      <Replay params={params} />
    </Suspense>
  );
}
