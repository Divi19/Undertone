import { useState, type FormEvent } from "react";
import { ArrowRight } from "lucide-react";
import { api, type AuthUser } from "../lib/api";
import { BrandMark } from "../App";

interface LoginViewProps {
  onSuccess: (user: AuthUser) => void;
}

export function LoginView({ onSuccess }: LoginViewProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const user = await api.login(username.trim(), password);
      onSuccess(user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0b0a09] px-4">
      <div className="w-full max-w-[390px] rounded-xl border border-[#3a342e] bg-[#13110f] p-8">
        <div className="mb-7 flex items-center gap-3.5">
          <BrandMark size={30} />
          <div>
            <h1 className="text-xl font-bold tracking-[-0.03em] text-white">Undertone</h1>
            <p className="text-sm text-[#c8c2ba]">Sign in with your Navidrome or Jellyfin account</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="login-username" className="mb-1.5 block text-sm font-medium text-white">
              Username
            </label>
            <input
              id="login-username"
              type="text"
              required
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full rounded-lg border border-[#3a342e] bg-[#0b0a09] px-3.5 py-2.5 text-sm text-white placeholder:text-[#8e867c] transition-colors focus:border-[#f97316] focus:outline-none"
              placeholder="your_username"
            />
          </div>

          <div>
            <label htmlFor="login-password" className="mb-1.5 block text-sm font-medium text-white">
              Password
            </label>
            <input
              id="login-password"
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-[#3a342e] bg-[#0b0a09] px-3.5 py-2.5 text-sm text-white placeholder:text-[#8e867c] transition-colors focus:border-[#f97316] focus:outline-none"
              placeholder="••••••••"
            />
          </div>

          {error && (
            <div className="rounded-lg border border-red-500/40 bg-red-500/15 px-3.5 py-2.5 text-sm text-red-200">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="mt-2 flex w-full items-center justify-center gap-2 rounded-lg bg-[#f97316] px-4 py-3 text-sm font-semibold text-[#0b0a09] transition-colors hover:bg-[#fb923c] disabled:opacity-50"
          >
            <span>{loading ? "Signing in…" : "Sign in"}</span>
            {!loading && <ArrowRight className="h-4 w-4" />}
          </button>
        </form>
      </div>
    </div>
  );
}
