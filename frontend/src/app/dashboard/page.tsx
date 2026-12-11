'use client';

import { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import {
  Bell,
  Search,
  Sparkles,
  Play,
  ArrowRight,
  TrendingUp,
  Film,
  Scissors,
  Coins,
  Crop,
  Captions,
  FolderOpen,
  Zap,
  Rocket,
  CheckCircle2,
  RefreshCw,
  Sliders,
  Download,
  MoreVertical,
  ArrowUpRight,
  Clock,
  Upload,
} from 'lucide-react';
import Sidebar from '@/components/Sidebar';
import StatusBadge from '@/components/StatusBadge';
import { YouTubeIcon } from '@/components/Icons';
import api, { getClips, getCredits, getMediaUrl } from '@/lib/api';
import GeminiUsage from '@/components/GeminiUsage';
import { useAuthStore } from '@/lib/store';
import type { Clip, CreditStatus, ProcessingStatus, Project } from '@/types';

function formatClipDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${rem.toString().padStart(2, '0')}`;
}

function SparklineChart({
  values,
  height = 72,
  idPrefix = 'cf-spark',
}: {
  values: number[];
  height?: number;
  idPrefix?: string;
}) {
  const pts = values.length >= 2 ? values : [24, 38, 32, 54, 48, 72, 84];
  const maxVal = Math.max(...pts, 10);
  const minVal = Math.min(...pts, 0);
  const span = Math.max(1, maxVal - minVal);
  const w = 260;
  const padY = 10;
  const innerH = height - padY * 2;

  const coords = pts.map((v, i) => ({
    x: (i / (pts.length - 1)) * w,
    y: padY + innerH - ((v - minVal) / span) * innerH,
  }));

  let lineD = `M ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`;
  for (let i = 1; i < coords.length; i++) {
    const prev = coords[i - 1];
    const curr = coords[i];
    const cx = ((prev.x + curr.x) / 2).toFixed(1);
    lineD += ` C ${cx} ${prev.y.toFixed(1)}, ${cx} ${curr.y.toFixed(1)}, ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
  }
  const areaD = `${lineD} L ${w} ${height} L 0 ${height} Z`;
  const last = coords[coords.length - 1];

  return (
    <svg viewBox={`0 0 ${w} ${height}`} className="w-full overflow-visible" style={{ height }}>
      <defs>
        <linearGradient id={`${idPrefix}-fill`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#a3e635" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#a3e635" stopOpacity="0.02" />
        </linearGradient>
      </defs>
      <path d={areaD} fill={`url(#${idPrefix}-fill)`} />
      <path d={lineD} fill="none" stroke="#65a30d" strokeWidth="2.5" strokeLinecap="round" />
      <circle cx={last.x} cy={last.y} r="4.5" fill="#84cc16" stroke="#ffffff" strokeWidth="2" />
    </svg>
  );
}

export default function DashboardPage() {
  const router = useRouter();
  const { user, hydrate } = useAuthStore();
  const searchInputRef = useRef<HTMLInputElement>(null);

  const [projects, setProjects] = useState<Project[]>([]);
  const [recentClips, setRecentClips] = useState<Clip[]>([]);
  const [creditStatus, setCreditStatus] = useState<CreditStatus | null>(null);
  const [loading, setLoading] = useState(true);

  const [searchQuery, setSearchQuery] = useState('');
  const [showQuickYoutube, setShowQuickYoutube] = useState(false);
  const [quickYoutubeUrl, setQuickYoutubeUrl] = useState('');
  const [youtubeSubmitting, setYoutubeSubmitting] = useState(false);
  const [youtubeError, setYoutubeError] = useState('');
  const [perfWindow, setPerfWindow] = useState<'7d' | 'all'>('7d');
  const [activeFeedTab, setActiveFeedTab] = useState<'clips' | 'projects'>('clips');
  const [notifOpen, setNotifOpen] = useState(false);

  const fetchDashboardData = async () => {
    try {
      setLoading(true);
      const [projRes, credRes] = await Promise.allSettled([
        api.get('/projects'),
        getCredits(),
      ]);

      let projList: Project[] = [];
      if (projRes.status === 'fulfilled') {
        const resData = projRes.value.data;
        projList = Array.isArray(resData) ? resData : resData.projects || [];
        setProjects(projList);
      }
      if (credRes.status === 'fulfilled') {
        setCreditStatus(credRes.value);
      }

      // Fetch real generated clips from the newest completed projects
      const completedProjects = projList.filter((p) => p.status === 'completed').slice(0, 4);
      if (completedProjects.length > 0) {
        const clipResults = await Promise.allSettled(
          completedProjects.map((p) => getClips(p.id))
        );
        const collected: Clip[] = [];
        for (const res of clipResults) {
          if (res.status === 'fulfilled' && Array.isArray(res.value)) {
            collected.push(...res.value);
          }
        }
        collected.sort((a, b) => (b.engagement_score || 0) - (a.engagement_score || 0));
        setRecentClips(collected);
        if (collected.length === 0 && projList.length > 0) {
          setActiveFeedTab('projects');
        }
      } else {
        setRecentClips([]);
        if (projList.length > 0) setActiveFeedTab('projects');
      }
    } catch (err) {
      console.error('Failed to load dashboard data:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    hydrate().then(() => {
      fetchDashboardData();
    });
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        searchInputRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const submitYoutube = async (urlToSubmit: string) => {
    const trimmed = urlToSubmit.trim();
    if (!trimmed) return;
    try {
      setYoutubeSubmitting(true);
      setYoutubeError('');
      const res = await api.post('/videos/youtube', { url: trimmed });
      const newProj = res.data;
      setQuickYoutubeUrl('');
      setSearchQuery('');
      router.push(`/processing/${newProj.project_id || newProj.id}`);
    } catch (err: any) {
      setYoutubeError(err?.response?.data?.detail || err?.message || 'Failed to submit YouTube URL');
      setShowQuickYoutube(true);
    } finally {
      setYoutubeSubmitting(false);
    }
  };

  const handleQuickYoutubeSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitYoutube(quickYoutubeUrl);
  };

  const isSearchYoutubeUrl = /(youtube\.com|youtu\.be)\//i.test(searchQuery.trim());

  const totalClips = projects.reduce((acc, p) => acc + (p.clips_count || 0), 0);
  const creditsLeft = creditStatus?.credits ?? user?.credits ?? user?.credits_remaining ?? 0;
  const planName = (creditStatus?.plan ?? user?.plan ?? 'free').toLowerCase();

  const avgScore =
    recentClips.length > 0
      ? Math.round(
          recentClips.reduce((acc, c) => acc + (c.engagement_score || 0), 0) / recentClips.length
        )
      : 0;

  const filteredProjects = projects.filter((p) =>
    (p.title || '').toLowerCase().includes(searchQuery.toLowerCase())
  );
  const filteredClips = recentClips.filter((c) =>
    (c.title || '').toLowerCase().includes(searchQuery.toLowerCase())
  );
  const visibleClips = filteredClips.slice(0, 4);
  const latestClip = recentClips[0];

  const windowProjects = perfWindow === '7d' ? projects.slice(0, 7) : projects;
  const windowClipCount = windowProjects.reduce((acc, p) => acc + (p.clips_count || 0), 0);
  const perfSparkValues =
    recentClips.length >= 3
      ? recentClips
          .slice(0, 7)
          .reverse()
          .map((c) => c.engagement_score || 65)
      : [42, 58, 52, 71, 66, 84, Math.max(75, avgScore || 88)];

  const activeJobsCount = projects.filter(
    (p) => p.status !== 'completed' && p.status !== 'failed'
  ).length;

  return (
    <div className="cf-app-shell">
      <Sidebar />

      <main className="cf-main-canvas relative overflow-y-auto px-5 py-6 lg:px-8 lg:py-7 pl-16 lg:pl-8">
        <div className="max-w-[1380px] mx-auto space-y-6">
          {/* ── Top Bar: Search + Ctrl+K + Actions ── */}
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5 flex-1 max-w-xl">
              <div className="relative flex-1">
                <Search className="w-4 h-4 absolute left-4 top-1/2 -translate-y-1/2 text-[#727468]" />
                <input
                  ref={searchInputRef}
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && isSearchYoutubeUrl) {
                      submitYoutube(searchQuery);
                    }
                  }}
                  placeholder="Search for clips, projects, or paste YouTube URL..."
                  className="w-full pl-11 pr-20 py-2.5 rounded-full bg-white/95 border border-[#141611]/10 text-sm text-[#141611] placeholder-[#828478] shadow-sm focus:outline-none focus:border-[#9ec918] focus:ring-2 focus:ring-[#d4fa4a]/40"
                />
                {isSearchYoutubeUrl ? (
                  <button
                    type="button"
                    onClick={() => submitYoutube(searchQuery)}
                    disabled={youtubeSubmitting}
                    className="absolute right-1.5 top-1/2 -translate-y-1/2 px-3 py-1 rounded-full cf-lime-btn text-xs font-bold"
                  >
                    {youtubeSubmitting ? 'Starting...' : 'Clip URL →'}
                  </button>
                ) : (
                  <span className="hidden sm:inline-flex items-center px-2.5 py-1 rounded-full bg-[#f1ede1] border border-[#141611]/10 text-[11px] font-semibold text-[#5a5c50] absolute right-2 top-1/2 -translate-y-1/2">
                    Ctrl + K
                  </span>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              {creditStatus && (
                <div className="hidden md:flex items-center gap-2 px-3.5 py-2 rounded-full bg-white/90 border border-[#141611]/10 text-xs font-medium text-[#525449] shadow-sm">
                  <Coins className="w-3.5 h-3.5 text-[#7ca808]" />
                  <span>
                    <strong className="text-[#141611]">{creditsLeft}</strong> credits ·{' '}
                    <strong className="text-[#141611]">
                      {creditStatus.monthly_uploads_used}/
                      {creditStatus.monthly_uploads_limit < 0
                        ? '∞'
                        : creditStatus.monthly_uploads_limit}
                    </strong>{' '}
                    uploads
                  </span>
                </div>
              )}

              <div className="relative">
                <button
                  type="button"
                  onClick={() => setNotifOpen(!notifOpen)}
                  aria-label="Live Notifications"
                  className="relative w-10 h-10 rounded-full bg-white/95 border border-[#141611]/10 flex items-center justify-center text-[#26281f] hover:bg-[#f1ede1] shadow-sm transition-colors"
                >
                  <Bell className="w-4 h-4" />
                  {activeJobsCount > 0 && (
                    <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-[#ef4444]" />
                  )}
                </button>
                {notifOpen && (
                  <div className="absolute right-0 mt-2 w-72 rounded-2xl bg-white border border-[#141611]/10 shadow-xl p-4 z-30 text-xs">
                    <p className="font-bold text-[#141611] mb-2">Pipeline Notifications</p>
                    {projects.slice(0, 3).map((p) => (
                      <Link
                        key={p.id}
                        href={p.status === 'completed' ? `/clips/${p.id}` : `/processing/${p.id}`}
                        onClick={() => setNotifOpen(false)}
                        className="flex items-center justify-between py-2 border-b last:border-0 border-[#141611]/10 hover:text-[#4c7a00]"
                      >
                        <span className="truncate max-w-[155px] font-medium">{p.title}</span>
                        <StatusBadge status={p.status as ProcessingStatus} className="scale-90" />
                      </Link>
                    ))}
                    {projects.length === 0 && (
                      <p className="text-[#6f7165]">No recent pipeline events yet.</p>
                    )}
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={fetchDashboardData}
                title="Refresh workspace"
                aria-label="Refresh workspace"
                className="w-10 h-10 rounded-full bg-white/95 border border-[#141611]/10 flex items-center justify-center text-[#26281f] hover:bg-[#f1ede1] shadow-sm transition-colors"
              >
                <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>
          </div>

          {/* ── Row 1: Obsidian Hero Banner + Your Performance ── */}
          {user && <GeminiUsage />}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Hero Banner */}
            <section className="lg:col-span-8 cf-dark-card rounded-[28px] p-7 sm:p-8 text-white relative overflow-hidden flex flex-col justify-between min-h-[270px]">
              {/* Atmospheric rings */}
              <div className="pointer-events-none absolute -right-12 -top-16 h-64 w-64 rounded-full border border-[#d4fa4a]/15" />
              <div className="pointer-events-none absolute right-24 -bottom-24 h-56 w-56 rounded-full bg-[#d4fa4a]/10 blur-2xl" />

              <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-center relative z-10">
                <div className="md:col-span-7 space-y-4">
                  <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/10 border border-white/15 text-xs font-medium text-[#e5e8db]">
                    <span>Bot is Online</span>
                    <span className="w-2 h-2 rounded-full bg-[#a3e635] shadow-[0_0_8px_#a3e635]" />
                  </div>

                  <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight leading-[1.12]">
                    Your Clipping Bot
                    <br />
                    is <span className="gradient-text-dark">Live &amp; Ready!</span>
                  </h1>

                  <p className="text-sm text-[#aeb2a4] max-w-md leading-relaxed">
                    Turn long videos into viral-worthy shorts with Smart AI Reframing and word-synced subtitles.
                  </p>

                  <div className="flex flex-wrap items-center gap-3 pt-1">
                    <Link
                      href="/upload"
                      className="inline-flex items-center gap-2 px-5 py-3 rounded-full cf-lime-btn text-xs sm:text-sm font-bold"
                    >
                      <Play className="w-3.5 h-3.5 fill-current" />
                      Start Clipping
                      <ArrowRight className="w-3.5 h-3.5" />
                    </Link>

                    <button
                      type="button"
                      onClick={() => setShowQuickYoutube((v) => !v)}
                      className="inline-flex items-center gap-2 px-5 py-3 rounded-full bg-white/10 hover:bg-white/15 border border-white/15 text-xs sm:text-sm font-semibold text-white transition-colors"
                    >
                      <YouTubeIcon className="w-3.5 h-3.5 text-[#ff5c5c]" />
                      {showQuickYoutube ? 'Hide Quick Paste' : 'Quick YouTube Link'}
                    </button>
                  </div>
                </div>

                {/* Sculptural 3D-inspired Play Tile & Feature Chips */}
                <div className="hidden md:flex md:col-span-5 items-center justify-end gap-3 relative">
                  <div className="relative flex items-center justify-center animate-float-slow mr-2">
                    <div className="w-28 h-28 rounded-[26px] bg-gradient-to-br from-[#2a2f1d] via-[#171911] to-[#0f100c] border border-[#d4fa4a]/45 shadow-[0_18px_40px_-8px_rgba(212,250,74,0.35)] flex items-center justify-center rotate-[-8deg]">
                      <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-[#e2ff66] to-[#9cd31c] flex items-center justify-center shadow-inner">
                        <Play className="w-8 h-8 text-[#11120e] fill-current ml-1" />
                      </div>
                    </div>
                    <div className="pointer-events-none absolute -inset-4 rounded-full border-2 border-[#d4fa4a]/30 rotate-[18deg]" />
                  </div>

                  <div className="space-y-2.5">
                    <Link
                      href="/upload"
                      className="flex items-center gap-2 px-3.5 py-2 rounded-2xl bg-[#1c1f15]/90 border border-white/12 text-xs font-medium text-[#e9ecdf] hover:border-[#d4fa4a]/50 transition-colors backdrop-blur-md"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-[#d4fa4a]" />
                      <span>Auto Detect Highlights</span>
                    </Link>
                    <Link
                      href={latestClip ? `/editor/${latestClip.id}` : '/upload'}
                      className="flex items-center gap-2 px-3.5 py-2 rounded-2xl bg-[#1c1f15]/90 border border-white/12 text-xs font-medium text-[#e9ecdf] hover:border-[#d4fa4a]/50 transition-colors backdrop-blur-md"
                    >
                      <Crop className="w-3.5 h-3.5 text-[#d4fa4a]" />
                      <span>Smart Reframe 9:16</span>
                    </Link>
                    <Link
                      href={latestClip ? `/editor/${latestClip.id}` : '/upload'}
                      className="flex items-center gap-2 px-3.5 py-2 rounded-2xl bg-[#1c1f15]/90 border border-white/12 text-xs font-medium text-[#e9ecdf] hover:border-[#d4fa4a]/50 transition-colors backdrop-blur-md"
                    >
                      <Captions className="w-3.5 h-3.5 text-[#d4fa4a]" />
                      <span>Word Synced Captions</span>
                    </Link>
                  </div>
                </div>
              </div>

              {/* Inline Quick Paste YouTube Form */}
              {showQuickYoutube && (
                <form
                  onSubmit={handleQuickYoutubeSubmit}
                  className="relative z-10 mt-5 pt-4 border-t border-white/10 flex flex-col sm:flex-row gap-2.5"
                >
                  <input
                    type="url"
                    required
                    value={quickYoutubeUrl}
                    onChange={(e) => {
                      setQuickYoutubeUrl(e.target.value);
                      setYoutubeError('');
                    }}
                    placeholder="Paste public YouTube URL (up to 5 hours)..."
                    className="flex-1 px-4 py-2.5 rounded-full bg-white/10 border border-white/15 text-sm text-white placeholder-[#9a9e8f] focus:outline-none focus:border-[#d4fa4a]"
                  />
                  <button
                    type="submit"
                    disabled={youtubeSubmitting}
                    className="px-5 py-2.5 rounded-full cf-lime-btn text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50"
                  >
                    {youtubeSubmitting ? (
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5" />
                    )}
                    {youtubeSubmitting ? 'Processing...' : 'Import & Clip'}
                  </button>
                </form>
              )}
              {youtubeError && (
                <p className="relative z-10 mt-2 text-xs text-rose-400">{youtubeError}</p>
              )}
            </section>

            {/* Your Performance */}
            <section
              id="analytics"
              className="lg:col-span-4 cf-card rounded-[28px] p-6 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-4">
                  <div className="flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-[#141611]" />
                    <h2 className="text-base font-bold text-[#141611]">Your Performance</h2>
                  </div>
                  <select
                    aria-label="Performance timeframe"
                    value={perfWindow}
                    onChange={(e) => setPerfWindow(e.target.value as '7d' | 'all')}
                    className="text-xs font-medium text-[#525449] bg-[#f1ede1] border border-[#141611]/10 rounded-full px-3 py-1 focus:outline-none"
                  >
                    <option value="7d">Recent 7</option>
                    <option value="all">All Time</option>
                  </select>
                </div>

                <div className="grid grid-cols-3 gap-2.5 mb-3">
                  <div className="cf-subcard rounded-2xl p-3 text-center">
                    <Film className="w-4 h-4 mx-auto text-[#141611] mb-1.5" />
                    <p className="text-xl font-extrabold text-[#141611] leading-none">
                      {windowProjects.length}
                    </p>
                    <p className="text-[11px] text-[#6d6f63] mt-1">Videos</p>
                    <span className="inline-block text-[10px] font-bold text-[#3f7a0b] mt-1">
                      Persisted
                    </span>
                  </div>

                  <div className="cf-subcard rounded-2xl p-3 text-center">
                    <Scissors className="w-4 h-4 mx-auto text-[#141611] mb-1.5" />
                    <p className="text-xl font-extrabold text-[#141611] leading-none">
                      {windowClipCount}
                    </p>
                    <p className="text-[11px] text-[#6d6f63] mt-1">Clips</p>
                    <span className="inline-block text-[10px] font-bold text-[#3f7a0b] mt-1">
                      {recentClips.length > 0 ? '↑ Active' : 'Ready'}
                    </span>
                  </div>

                  <div className="cf-subcard rounded-2xl p-3 text-center">
                    <Sparkles className="w-4 h-4 mx-auto text-[#141611] mb-1.5" />
                    <p className="text-xl font-extrabold text-[#141611] leading-none">
                      {avgScore > 0 ? `${avgScore}` : creditsLeft}
                    </p>
                    <p className="text-[11px] text-[#6d6f63] mt-1">
                      {avgScore > 0 ? 'Avg Score' : 'Credits'}
                    </p>
                    <span className="inline-block text-[10px] font-bold text-[#3f7a0b] mt-1">
                      {avgScore > 0 ? 'AI QC' : planName}
                    </span>
                  </div>
                </div>
              </div>

              <div className="pt-1">
                <SparklineChart values={perfSparkValues} height={68} idPrefix="perf" />
              </div>
            </section>
          </div>

          {/* ── Row 2: Recent Clips (or Projects toggle) + Live Activity ── */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <section className="lg:col-span-8 cf-card rounded-[28px] p-6">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 rounded-xl bg-[#141611] text-[#d4fa4a] flex items-center justify-center">
                    <Play className="w-4 h-4 fill-current ml-0.5" />
                  </div>
                  <h2 className="text-base font-bold text-[#141611]">
                    {activeFeedTab === 'clips' ? 'Recent Clips' : 'Recent Video Projects'}
                  </h2>
                  <div className="inline-flex rounded-full bg-[#f1ede1] border border-[#141611]/10 p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setActiveFeedTab('clips')}
                      className={`px-3 py-1 rounded-full font-semibold transition-all ${
                        activeFeedTab === 'clips'
                          ? 'bg-[#141611] text-white'
                          : 'text-[#66685c] hover:text-[#141611]'
                      }`}
                    >
                      Clips ({recentClips.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveFeedTab('projects')}
                      className={`px-3 py-1 rounded-full font-semibold transition-all ${
                        activeFeedTab === 'projects'
                          ? 'bg-[#141611] text-white'
                          : 'text-[#66685c] hover:text-[#141611]'
                      }`}
                    >
                      Projects ({projects.length})
                    </button>
                  </div>
                </div>

                <Link
                  href="/projects"
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#f1ede1] hover:bg-[#e7e1d1] border border-[#141611]/10 text-xs font-semibold text-[#141611] transition-colors"
                >
                  View All <ArrowRight className="w-3.5 h-3.5" />
                </Link>
              </div>

              {loading ? (
                <div className="py-14 text-center">
                  <RefreshCw className="w-7 h-7 animate-spin mx-auto text-[#65a30d] mb-2" />
                  <p className="text-sm text-[#6d6f63]">Loading your clips and projects...</p>
                </div>
              ) : activeFeedTab === 'clips' ? (
                visibleClips.length === 0 ? (
                  <div className="py-12 text-center rounded-2xl border border-dashed border-[#141611]/15 bg-[#f7f4ec]">
                    <Film className="w-10 h-10 text-[#8f9184] mx-auto mb-2.5" />
                    <h3 className="font-bold text-sm text-[#141611]">No clips ready yet</h3>
                    <p className="text-xs text-[#6d6f63] mt-1 mb-4">
                      Upload a video or paste a YouTube URL to auto-generate vertical &amp; landscape shorts.
                    </p>
                    <Link
                      href="/upload"
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-full cf-lime-btn text-xs font-bold"
                    >
                      <Upload className="w-3.5 h-3.5" /> Create First Clip
                    </Link>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
                    {visibleClips.map((clip) => (
                      <div
                        key={clip.id}
                        className="group rounded-2xl bg-white border border-[#141611]/8 overflow-hidden shadow-sm hover:shadow-md hover:border-[#84cc16]/60 transition-all flex flex-col justify-between"
                      >
                        <Link
                          href={`/editor/${clip.id}`}
                          className="relative block aspect-[16/10] bg-[#141611] overflow-hidden"
                        >
                          {clip.thumbnail_url ? (
                            <img
                              src={getMediaUrl(clip.thumbnail_url)}
                              alt={clip.title}
                              className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                            />
                          ) : clip.video_url ? (
                            <video
                              src={getMediaUrl(clip.video_url)}
                              preload="metadata"
                              muted
                              className="w-full h-full object-cover"
                            />
                          ) : (
                            <div className="w-full h-full flex items-center justify-center text-white/50">
                              <Film className="w-7 h-7" />
                            </div>
                          )}

                          <span className="absolute bottom-2 right-2 px-2 py-0.5 rounded-md bg-black/75 text-white text-[11px] font-bold backdrop-blur-sm">
                            {formatClipDuration(clip.duration || clip.end_time - clip.start_time)}
                          </span>
                          <span className="absolute top-2 left-2 px-2 py-0.5 rounded-full bg-[#141611]/80 text-[#d4fa4a] text-[10px] font-bold backdrop-blur-sm">
                            {clip.aspect_ratio}
                          </span>
                        </Link>

                        <div className="p-3">
                          <div className="flex items-start justify-between gap-2">
                            <Link
                              href={`/editor/${clip.id}`}
                              className="text-xs font-bold text-[#141611] line-clamp-1 hover:text-[#4d7c0f]"
                            >
                              {clip.title}
                            </Link>
                            <Link
                              href={`/editor/${clip.id}`}
                              title="Open in Editor"
                              className="text-[#85877b] hover:text-[#141611]"
                            >
                              <MoreVertical className="w-3.5 h-3.5" />
                            </Link>
                          </div>

                          <div className="flex items-center justify-between text-[11px] text-[#6d6f63] mt-2">
                            <span className="inline-flex items-center gap-1">
                              <Sparkles className="w-3 h-3 text-[#65a30d]" />
                              Score {Math.round(clip.engagement_score || 0)}
                            </span>
                            <div className="flex items-center gap-1.5">
                              <Link
                                href={`/editor/${clip.id}`}
                                className="p-1 rounded-md hover:bg-[#f1ede1] text-[#141611]"
                                title="Edit Captions & Reframe"
                              >
                                <Sliders className="w-3 h-3" />
                              </Link>
                              <Link
                                href={`/download/${clip.id}`}
                                className="p-1 rounded-md hover:bg-[#d4fa4a]/50 text-[#141611]"
                                title="Export HD"
                              >
                                <Download className="w-3 h-3" />
                              </Link>
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )
              ) : filteredProjects.length === 0 ? (
                <div className="py-12 text-center rounded-2xl border border-dashed border-[#141611]/15 bg-[#f7f4ec]">
                  <FolderOpen className="w-10 h-10 text-[#8f9184] mx-auto mb-2" />
                  <p className="text-sm font-semibold text-[#141611]">No matching projects</p>
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead>
                      <tr className="border-b border-[#141611]/10 text-xs text-[#6d6f63]">
                        <th className="pb-2.5 font-semibold">Project</th>
                        <th className="pb-2.5 font-semibold">Source</th>
                        <th className="pb-2.5 font-semibold">Status</th>
                        <th className="pb-2.5 font-semibold">Clips</th>
                        <th className="pb-2.5 font-semibold text-right">Open</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#141611]/8">
                      {filteredProjects.slice(0, 5).map((project) => (
                        <tr key={project.id} className="hover:bg-[#f1ede1]/70 transition-colors">
                          <td className="py-3 pr-3 font-semibold text-[#141611]">
                            <Link
                              href={
                                project.status === 'completed'
                                  ? `/clips/${project.id}`
                                  : `/processing/${project.id}`
                              }
                              className="hover:text-[#4d7c0f] line-clamp-1"
                            >
                              {project.title || 'Untitled Video'}
                            </Link>
                          </td>
                          <td className="py-3 text-xs text-[#525449]">
                            {project.source_type === 'youtube' ? 'YouTube' : 'Upload'}
                          </td>
                          <td className="py-3">
                            <StatusBadge status={project.status as ProcessingStatus} />
                          </td>
                          <td className="py-3 font-semibold text-[#141611]">
                            {project.clips_count || 0}
                          </td>
                          <td className="py-3 text-right">
                            <Link
                              href={
                                project.status === 'completed'
                                  ? `/clips/${project.id}`
                                  : `/processing/${project.id}`
                              }
                              className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[#141611] text-white text-xs font-semibold hover:bg-[#2a2d22]"
                            >
                              {project.status === 'completed' ? 'Clips' : 'Track'}
                              <ArrowRight className="w-3 h-3" />
                            </Link>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            {/* Live Activity Feed */}
            <section className="lg:col-span-4 cf-card rounded-[28px] p-6 flex flex-col">
              <div className="flex items-center gap-2 mb-4">
                <span className="w-2.5 h-2.5 rounded-full bg-[#84cc16] shadow-[0_0_8px_#84cc16]" />
                <h2 className="text-base font-bold text-[#141611]">Live Activity</h2>
              </div>

              <div className="space-y-3.5 flex-1">
                {recentClips.slice(0, 2).map((clip) => (
                  <Link
                    key={`act-clip-${clip.id}`}
                    href={`/editor/${clip.id}`}
                    className="flex items-center justify-between gap-3 p-2.5 rounded-2xl hover:bg-[#f1ede1] transition-colors group"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="w-9 h-9 rounded-full bg-[#d4fa4a] text-[#141611] flex items-center justify-center flex-shrink-0">
                        <Upload className="w-4 h-4" />
                      </div>
                      <div className="min-w-0">
                        <p className="text-xs font-bold text-[#141611] truncate group-hover:text-[#4d7c0f]">
                          {clip.title}
                        </p>
                        <p className="text-[11px] text-[#6d6f63]">
                          {clip.aspect_ratio} · {clip.has_captions ? 'Subtitles ON' : 'Clean Video'}
                        </p>
                      </div>
                    </div>
                    {clip.thumbnail_url ? (
                      <img
                        src={getMediaUrl(clip.thumbnail_url)}
                        alt=""
                        className="w-10 h-10 rounded-xl object-cover flex-shrink-0 border border-[#141611]/10"
                      />
                    ) : (
                      <ArrowUpRight className="w-4 h-4 text-[#6d6f63] flex-shrink-0" />
                    )}
                  </Link>
                ))}

                {projects.slice(0, 3).map((p) => (
                  <Link
                    key={`act-proj-${p.id}`}
                    href={p.status === 'completed' ? `/clips/${p.id}` : `/processing/${p.id}`}
                    className="flex items-center justify-between gap-3 p-2.5 rounded-2xl hover:bg-[#f1ede1] transition-colors"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div
                        className={`w-9 h-9 rounded-full flex items-center justify-center flex-shrink-0 ${
                          p.status === 'completed'
                            ? 'bg-[#65a30d]/20 text-[#3f7a0b]'
                            : p.status === 'failed'
                            ? 'bg-rose-500/15 text-rose-600'
                            : 'bg-amber-500/15 text-amber-700'
                        }`}
                      >
                        {p.status === 'completed' ? (
                          <CheckCircle2 className="w-4 h-4" />
                        ) : (
                          <Clock className="w-4 h-4" />
                        )}
                      </div>
                      <div className="min-w-0">
                        <p className="text-xs font-bold text-[#141611] truncate">
                          {p.title || 'Project'}
                        </p>
                        <p className="text-[11px] text-[#6d6f63] capitalize">
                          {p.status.replace('_', ' ')} · {p.clips_count || 0} clips
                        </p>
                      </div>
                    </div>
                    <ArrowUpRight className="w-4 h-4 text-[#7c7f72] flex-shrink-0" />
                  </Link>
                ))}

                {projects.length === 0 && recentClips.length === 0 && (
                  <p className="text-xs text-[#6d6f63] py-6 text-center">
                    Pipeline events and completed exports will appear here live.
                  </p>
                )}
              </div>
            </section>
          </div>

          {/* ── Row 3: Quick Tools + Growth Overview + Go Viral Promo ── */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-12 gap-5">
            {/* Quick Tools */}
            <section className="lg:col-span-5 cf-card rounded-[28px] p-6">
              <div className="flex items-center gap-2 mb-4">
                <Zap className="w-4 h-4 text-[#141611]" />
                <h2 className="text-base font-bold text-[#141611]">Quick Tools</h2>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <Link
                  href="/upload"
                  className="rounded-2xl cf-lime-btn p-4 flex flex-col items-center justify-center text-center gap-2.5 min-h-[104px]"
                >
                  <Scissors className="w-5 h-5" />
                  <span className="text-xs font-bold leading-tight">Create Clips</span>
                </Link>

                <Link
                  href={latestClip ? `/editor/${latestClip.id}` : '/upload'}
                  className="cf-subcard rounded-2xl p-4 flex flex-col items-center justify-center text-center gap-2.5 min-h-[104px] hover:border-[#84cc16] transition-colors"
                >
                  <Crop className="w-5 h-5 text-[#141611]" />
                  <span className="text-xs font-semibold text-[#141611] leading-tight">
                    Auto Reframe
                  </span>
                </Link>

                <Link
                  href={latestClip ? `/editor/${latestClip.id}` : '/upload'}
                  className="cf-subcard rounded-2xl p-4 flex flex-col items-center justify-center text-center gap-2.5 min-h-[104px] hover:border-[#84cc16] transition-colors"
                >
                  <Captions className="w-5 h-5 text-[#141611]" />
                  <span className="text-xs font-semibold text-[#141611] leading-tight">
                    Add Captions
                  </span>
                </Link>

                <Link
                  href="/projects"
                  className="cf-subcard rounded-2xl p-4 flex flex-col items-center justify-center text-center gap-2.5 min-h-[104px] hover:border-[#84cc16] transition-colors"
                >
                  <FolderOpen className="w-5 h-5 text-[#141611]" />
                  <span className="text-xs font-semibold text-[#141611] leading-tight">
                    All Projects
                  </span>
                </Link>
              </div>
            </section>

            {/* Growth Overview */}
            <section className="lg:col-span-4 cf-card rounded-[28px] p-6 flex flex-col justify-between">
              <div className="flex items-center justify-between gap-2 mb-3">
                <div className="flex items-center gap-2">
                  <TrendingUp className="w-4 h-4 text-[#141611]" />
                  <h2 className="text-base font-bold text-[#141611]">Engagement Overview</h2>
                </div>
                <span className="text-[11px] font-semibold text-[#525449] bg-[#f1ede1] px-2.5 py-1 rounded-full">
                  This Month
                </span>
              </div>

              <div className="flex items-end justify-between gap-3">
                <div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-3xl font-extrabold text-[#141611] tracking-tight">
                      {avgScore > 0 ? `${avgScore}%` : `${totalClips}`}
                    </span>
                    <span className="text-base font-bold text-[#4d7c0f]">↑</span>
                  </div>
                  <p className="text-xs text-[#6d6f63] mt-0.5">
                    {avgScore > 0 ? 'Avg editorial score' : 'Clips generated total'}
                  </p>
                </div>

                <div className="w-40 flex-shrink-0">
                  <SparklineChart values={perfSparkValues} height={58} idPrefix="growth" />
                </div>
              </div>
            </section>

            {/* Go Viral Promo Card */}
            <section className="md:col-span-2 lg:col-span-3 cf-dark-card rounded-[28px] p-6 text-white relative overflow-hidden flex flex-col justify-between">
              <div className="pointer-events-none absolute -right-4 top-2 w-24 h-24 rounded-full bg-[#d4fa4a]/20 blur-2xl" />
              <div className="relative z-10 flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-1 text-[#d4fa4a] mb-2">
                    <Sparkles className="w-4 h-4" />
                  </div>
                  <h3 className="text-base font-extrabold leading-snug">
                    Go Viral with ClipForge
                  </h3>
                  <p className="text-xs text-[#a5a99b] mt-1">
                    Smarter clips. Bigger reach.
                  </p>
                </div>
                <div className="w-11 h-11 rounded-2xl bg-white/10 border border-[#d4fa4a]/30 flex items-center justify-center flex-shrink-0 animate-float-slow">
                  <Rocket className="w-5 h-5 text-[#d4fa4a]" />
                </div>
              </div>

              <Link
                href="/pricing"
                className="relative z-10 mt-5 inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-full cf-lime-btn text-xs font-bold w-full"
              >
                {planName === 'free' ? 'Upgrade Now' : 'View Plans'}
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}
