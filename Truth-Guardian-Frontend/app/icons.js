function Icon({ children, ...props }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>
      {children}
    </svg>
  );
}

export function Shield() {
  return <Icon><path d="M12 2c2.8 2 5.5 2.9 9 3.2v6.2c0 4.7-3.1 8.3-9 10.6-5.9-2.3-9-5.9-9-10.6V5.2C6.5 4.9 9.2 4 12 2Z" /><path d="m8 12 2.7 2.7 5.4-5.4" /></Icon>;
}

export function Person() {
  return <Icon><circle cx="12" cy="7" r="4" /><path d="M4.5 20c0-3.6 2.4-5.4 7.5-5.4s7.5 1.8 7.5 5.4" /></Icon>;
}

export function Sparkles() {
  return <Icon fill="currentColor" stroke="none"><path d="M15.5 2c1 4.4 2.6 6 7 7-4.4 1-6 2.6-7 7-1-4.4-2.6-6-7-7 4.4-1 6-2.6 7-7ZM7.5 11c.8 3.4 2.1 4.7 5.5 5.5-3.4.8-4.7 2.1-5.5 5.5-.8-3.4-2.1-4.7-5.5-5.5 3.4-.8 4.7-2.1 5.5-5.5Z" /></Icon>;
}

export function Pencil() {
  return <Icon><path d="m4 16-.8 4.8L8 20l11.5-11.5a2.8 2.8 0 1 0-4-4L4 16Z" /><path d="m14 6 4 4" /></Icon>;
}

export function Plus() {
  return <Icon><path d="M12 3v18M3 12h18" /></Icon>;
}

export function Arrow() {
  return <Icon><path d="M3 12h17m-7-7 7 7-7 7" /></Icon>;
}

export function Close() {
  return <Icon><path d="m6 6 12 12M18 6 6 18" /></Icon>;
}

export function Paperclip() {
  return <Icon><path d="m8 13 6.7-6.7a2 2 0 0 1 2.8 2.8L9 17.6a3.5 3.5 0 0 1-5-5l9-9a5 5 0 0 1 7.1 7.1l-9.2 9.2" /></Icon>;
}
