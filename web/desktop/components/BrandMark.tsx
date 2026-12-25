export function BrandMark({ size = 24 }: { size?: number }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      width={size}
      height={size}
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <defs>
        <linearGradient id="sc-d-red" x1="32" y1="6" x2="32" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FF5C77" />
          <stop offset="50%" stopColor="#FF3B5C" />
          <stop offset="100%" stopColor="#E11D48" />
        </linearGradient>
        <linearGradient id="sc-d-blue" x1="6" y1="32" x2="58" y2="32" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38BDF8" />
          <stop offset="50%" stopColor="#2563EB" />
          <stop offset="100%" stopColor="#38BDF8" />
        </linearGradient>
      </defs>
      <path
        d="M 31.0 6.9 Q 32.0 5.8 33.0 6.9 L 42.9 16.4 Q 43.8 17.5 42.4 17.5 H 21.6 Q 20.2 17.5 21.1 16.4 Z"
        fill="url(#sc-d-red)"
      />
      <path
        d="M 31.0 57.1 Q 32.0 58.2 33.0 57.1 L 42.9 47.6 Q 43.8 46.5 42.4 46.5 H 21.6 Q 20.2 46.5 21.1 47.6 Z"
        fill="url(#sc-d-red)"
      />
      <path
        d="M 6.9 31.0 Q 5.8 32.0 6.9 33.0 L 16.4 42.9 Q 17.5 43.8 17.5 42.4 V 21.6 Q 17.5 20.2 16.4 21.1 Z"
        fill="url(#sc-d-blue)"
      />
      <path
        d="M 57.1 31.0 Q 58.2 32.0 57.1 33.0 L 47.6 42.9 Q 46.5 43.8 46.5 42.4 V 21.6 Q 46.5 20.2 47.6 21.1 Z"
        fill="url(#sc-d-blue)"
      />
      <path
        d="M 23.8 32 L 27.9 25.6 L 36.1 38.4 L 40.2 32"
        stroke="#F8FAFC"
        strokeWidth="4.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
