import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  async rewrites() {
    const predictionApiOrigin = process.env.PREDICTION_API_ORIGIN;
    if (!predictionApiOrigin) return [];
    return [
      {
        source: "/api/:path*",
        destination: `${predictionApiOrigin}/api/:path*`,
      },
    ];
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
