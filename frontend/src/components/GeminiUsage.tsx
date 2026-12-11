'use client';

import { useEffect, useState } from 'react';
import api from '@/lib/api';

type Usage = {
  model: string;
  used: number;
  limit: number | null;
  percent: number | null;
  resets_at: string;
};

export default function GeminiUsage() {
  const [usage, setUsage] = useState<Usage | null>(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function refresh() {
      try {
        const { data } = await api.get<Usage | null>('/users/gemini-usage', {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setUsage(data);
        setUnavailable(false);
      } catch {
        if (!controller.signal.aborted) setUnavailable(true);
      }
    }

    void refresh();
    const timer = window.setInterval(refresh, 30_000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, []);

  if (!usage && !unavailable) return null;

  return (
    <section className="cf-card mb-6 rounded-[24px] p-5 sm:p-6" aria-label="Gemini daily usage">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="font-bold text-[#141611]">Gemini daily usage</h2>
          {usage && <p className="text-xs text-[#5a5c50]">{usage.model}</p>}
        </div>
        {usage?.percent != null && (
          <span className="text-sm font-bold text-[#365a06]">{usage.percent}% used</span>
        )}
      </div>
      {unavailable ? (
        <p className="mt-3 text-sm text-[#5a5c50]">Usage is temporarily unavailable.</p>
      ) : usage && (
        <>
          {usage.limit != null && usage.limit > 0 && (
            <progress
              className="mt-3 block h-2 w-full accent-[#86ad1c]"
              max={usage.limit}
              value={Math.min(usage.used, usage.limit)}
              aria-label="Gemini daily requests used"
            />
          )}
          <div className="mt-3 flex flex-wrap justify-between gap-2 text-sm text-[#5a5c50]">
            <span>
              {usage.used} {usage.limit != null && `of ${usage.limit} `}accepted requests
            </span>
            <span>
              Resets <time dateTime={usage.resets_at}>
                {new Intl.DateTimeFormat(undefined, {
                  month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short',
                }).format(new Date(usage.resets_at))}
              </time>
            </span>
          </div>
          <p className="mt-2 text-xs text-[#5a5c50]">
            Counts ClipForge requests since tracking began.
            {usage.limit === null && ' Set the daily limit from Google AI Studio to see the percentage.'}
          </p>
        </>
      )}
    </section>
  );
}
