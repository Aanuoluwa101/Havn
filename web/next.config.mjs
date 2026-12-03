// The browser only ever talks to this app; /api/* is passed on to the FastAPI
// backend (havn/api.py), so there is no CORS to configure.
const API_URL = process.env.HAVN_API_URL ?? "http://127.0.0.1:8000";

/** @type {import('next').NextConfig} */
const nextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/api/:path*` }];
  },
};

export default nextConfig;
