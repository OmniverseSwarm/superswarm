"use client";

import { useRouter } from "next/navigation";
import { useId, useState } from "react";

import { CloseIcon, FileIcon, UploadIcon } from "@/components/icons";
import { ACCEPTED, MAX_FILE_BYTES, createProject, formatBytes } from "@/lib/swarm";

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

function rejectReason(file: File) {
  const dot = file.name.lastIndexOf(".");
  const ext = dot < 0 ? "" : file.name.slice(dot).toLowerCase();
  if (!ACCEPTED.includes(ext)) return `${file.name} is not Markdown, PDF, TXT, CSV or JSON`;
  if (file.size > MAX_FILE_BYTES) return `${file.name} is larger than 25 MB`;
  return null;
}

export default function CreateProject() {
  const router = useRouter();
  const inputId = useId();
  const goalId = useId();
  const [files, setFiles] = useState<File[]>([]);
  const [goal, setGoal] = useState("");
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  function addFiles(list: FileList | null) {
    if (!list) return;
    const incoming = Array.from(list);
    const problems = incoming.map(rejectReason).filter(Boolean);
    const accepted = incoming.filter((f) => !rejectReason(f));
    setFiles((current) => {
      const names = new Set(current.map((f) => f.name));
      return [...current, ...accepted.filter((f) => !names.has(f.name))];
    });
    setError(problems.length ? problems.join(". ") : null);
  }

  async function submit() {
    setSubmitting(true);
    setError(null);
    try {
      const run = await createProject(goal.trim(), files);
      router.push(`/projects/${run.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create the project");
      setSubmitting(false);
    }
  }

  const ready = files.length > 0 && goal.trim().length > 0 && !submitting;

  return (
    <main className="flex min-h-screen justify-center bg-white px-4 py-14">
      <div className="flex w-full max-w-[564px] flex-col justify-center gap-8">
        <label
          htmlFor={inputId}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            addFiles(e.dataTransfer.files);
          }}
          className={`flex h-44 cursor-pointer flex-col items-center justify-center gap-2.5 rounded-xl border-[1.5px] border-dashed p-6 text-center focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[#1F1F1F] ${
            dragging ? "border-[#1F1F1F] bg-[#F2F2F2]" : "border-[#9D9D9D] bg-[#FAFAFA]"
          }`}
        >
          <UploadIcon />
          <span className="text-lg font-semibold text-[#1F1F1F]">
            Drag &amp; drop files here, or browse
          </span>
          <span className="text-sm text-[#717171]">
            Markdown, PDF, TXT, CSV or JSON, up to 25 MB each
          </span>
          <input
            id={inputId}
            type="file"
            multiple
            accept={ACCEPTED.join(",")}
            className="sr-only"
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </label>

        {files.length > 0 && (
          <section className="flex flex-col gap-2" aria-label="Context files">
            <h2 className="text-sm font-semibold text-[#717171]">
              Context files ({files.length})
            </h2>
            <ul className="flex flex-col gap-2">
              {files.map((file) => (
                <li
                  key={file.name}
                  className="flex items-center gap-3.5 rounded-[10px] border border-[#E2E2E2] bg-white px-4 py-3"
                >
                  <FileIcon />
                  <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="truncate text-base text-[#1F1F1F]">{file.name}</span>
                    <span className="text-[13px] text-[#717171]">{formatBytes(file.size)}</span>
                  </div>
                  <button
                    type="button"
                    aria-label={`Remove ${file.name}`}
                    onClick={() => setFiles((current) => current.filter((f) => f !== file))}
                    className="grid size-6 place-items-center rounded hover:bg-[#F2F2F2]"
                  >
                    <CloseIcon />
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        <label htmlFor={goalId} className="sr-only">
          Goal
        </label>
        <textarea
          id={goalId}
          value={goal}
          onChange={(e) => setGoal(e.target.value)}
          placeholder="What should the swarm do with these files?"
          className="h-[199px] w-full resize-none rounded-[18px] border-2 border-black bg-white p-5 text-base text-[#1F1F1F] outline-none placeholder:text-[#717171] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1F1F1F]"
        />

        {error && (
          <p role="alert" className="-mt-4 text-sm text-[#D92D20]">
            {error}
          </p>
        )}

        <footer className="flex items-center justify-between">
          <span className="text-sm text-[#717171]">{plural(files.length, "file")} ready</span>
          <button
            type="button"
            disabled={!ready}
            onClick={submit}
            className="rounded-[10px] bg-[#1F1F1F] px-7 py-3.5 text-base font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            {submitting ? "Creating…" : "Create Project"}
          </button>
        </footer>
      </div>
    </main>
  );
}
