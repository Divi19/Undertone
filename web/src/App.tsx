import { useEffect, useState } from "react";
import { Activity, Layers, LogOut, Map, Sparkles } from "lucide-react";
import { api, type AuthUser, type PreviewTrack } from "./lib/api";
import { LoginView } from "./components/LoginView";
import { DoctorView } from "./components/DoctorView";
import { BuilderView } from "./components/BuilderView";
import { ClustersView } from "./components/ClustersView";
import { VibeMapView } from "./components/VibeMapView";
import { PreviewBar } from "./components/PreviewBar";

type Tab = "builder" | "clusters" | "map" | "doctor";

export function BrandMark({ size = 26 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect x="2" y="11" width="3.5" height="10" rx="1.25" fill="#ffffff" />
      <rect x="7.5" y="6" width="3.5" height="16" rx="1.25" fill="#f97316" />
      <rect x="13" y="3" width="3.5" height="22" rx="1.25" fill="#f97316" />
      <rect x="18.5" y="8" width="3.5" height="13" rx="1.25" fill="#ffffff" />
      <rect x="24" y="13" width="2.5" height="6" rx="1" fill="#a8a29e" />
    </svg>
  );
}

export default function App() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [tab, setTab] = useState<Tab>("builder");
  const [previewTrack, setPreviewTrack] = useState<PreviewTrack | null>(null);

  useEffect(() => {
    api
      .me()
      .then((u) => setUser(u))
      .catch(() => setUser(null))
      .finally(() => setCheckingAuth(false));
  }, []);

  async function handleLogout() {
    await api.logout();
    setUser(null);
    setPreviewTrack(null);
  }

  if (checkingAuth) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#0b0a09] text-sm text-[#c8c2ba]">
        Loading Undertone…
      </div>
    );
  }

  if (!user) {
    return <LoginView onSuccess={setUser} />;
  }

  const navItems: { id: Tab; label: string; icon: React.ReactNode }[] = [
    { id: "builder", label: "Playlist Builder", icon: <Sparkles className="h-4 w-4" /> },
    { id: "clusters", label: "Taste Clusters", icon: <Layers className="h-4 w-4" /> },
    { id: "map", label: "2D Vibe Map", icon: <Map className="h-4 w-4" /> },
    { id: "doctor", label: "Status & Doctor", icon: <Activity className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-[#0b0a09] pb-28 text-white">
      <header className="sticky top-0 z-30 border-b border-[#3a342e] bg-[#0f0e0c]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-[72px] max-w-6xl items-center justify-between gap-6 px-6">
          <div className="flex items-center gap-8">
            <button
              type="button"
              onClick={() => setTab("builder")}
              className="flex items-center gap-3 rounded-lg py-1 text-left transition-opacity hover:opacity-90"
              title="Back to Playlist Builder"
            >
              <BrandMark size={26} />
              <span className="text-xl font-bold tracking-[-0.03em] text-white">
                Undertone
              </span>
            </button>

            <nav className="flex h-[72px] items-center gap-1" aria-label="Primary">
              {navItems.map((item) => {
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setTab(item.id)}
                    aria-current={active ? "page" : undefined}
                    className={`relative inline-flex h-[72px] items-center gap-2 px-3.5 text-sm font-medium transition-colors duration-150 ${
                      active
                        ? "text-white"
                        : "text-[#b8b2a8] hover:text-white"
                    }`}
                  >
                    <span className={active ? "text-[#f97316]" : "text-current"}>
                      {item.icon}
                    </span>
                    <span className="hidden md:inline">{item.label}</span>
                    {active && (
                      <span className="absolute inset-x-2 bottom-0 h-[3px] rounded-t-full bg-[#f97316]" />
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-4">
            <span className="font-mono text-sm font-medium text-white">
              {user.display_name}
            </span>
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-white px-3.5 py-2 text-xs font-semibold text-[#0b0a09] transition-colors hover:bg-[#e5e2dc]"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span>Sign out</span>
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-9">
        {tab === "builder" && <BuilderView onPreview={setPreviewTrack} />}
        {tab === "clusters" && <ClustersView onPreview={setPreviewTrack} />}
        {tab === "map" && <VibeMapView onPreview={setPreviewTrack} />}
        {tab === "doctor" && <DoctorView />}
      </main>

      <PreviewBar track={previewTrack} onClose={() => setPreviewTrack(null)} />
    </div>
  );
}
