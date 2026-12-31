import { useEffect, useState } from "react";
import { Activity, Disc3, Layers, LogOut, Map, Sparkles } from "lucide-react";
import { api, type AuthUser, type PreviewTrack } from "./lib/api";
import { LoginView } from "./components/LoginView";
import { DoctorView } from "./components/DoctorView";
import { BuilderView } from "./components/BuilderView";
import { ClustersView } from "./components/ClustersView";
import { VibeMapView } from "./components/VibeMapView";
import { PreviewBar } from "./components/PreviewBar";

type Tab = "builder" | "clusters" | "map" | "doctor";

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
      <div className="flex min-h-screen items-center justify-center bg-[#0a0b0f] text-sm text-zinc-400">
        Loading Undertone...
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
    <div className="min-h-screen bg-[#0a0b0f] pb-24 text-zinc-100">
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-[#0a0b0f]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-500/15 text-amber-400">
              <Disc3 className="h-4 w-4" />
            </div>
            <span className="text-base font-semibold tracking-tight text-zinc-100">Undertone</span>
          </div>

          <nav className="flex items-center gap-1 rounded-lg border border-zinc-800/80 bg-[#12141c] p-1">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  tab === item.id
                    ? "bg-amber-500 text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                {item.icon}
                <span className="hidden sm:inline">{item.label}</span>
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-3 text-xs">
            <span className="text-zinc-400">{user.display_name}</span>
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 px-2.5 py-1.5 text-zinc-300 hover:border-zinc-600"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6">
        {tab === "builder" && <BuilderView onPreview={setPreviewTrack} />}
        {tab === "clusters" && <ClustersView onPreview={setPreviewTrack} />}
        {tab === "map" && <VibeMapView onPreview={setPreviewTrack} />}
        {tab === "doctor" && <DoctorView />}
      </main>

      <PreviewBar track={previewTrack} onClose={() => setPreviewTrack(null)} />
    </div>
  );
}
