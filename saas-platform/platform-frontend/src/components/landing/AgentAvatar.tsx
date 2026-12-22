// Painted stock avatars from mindroom-ai/assets, resized to 400px WebP in public/avatars.
export type AvatarName =
  | 'builder'
  | 'code'
  | 'data'
  | 'email'
  | 'general'
  | 'helper'
  | 'home'
  | 'mind'
  | 'news'
  | 'phone'
  | 'planner'
  | 'research'
  | 'router'
  | 'summary'
  | 'writer'

export function AgentAvatar({ name, size = 32, className = '' }: { name: AvatarName; size?: number | '100%'; className?: string }) {
  const pixels = typeof size === 'number' ? size : undefined

  return (
    <img
      src={`/avatars/${name}.webp`}
      alt=""
      width={pixels}
      height={pixels}
      loading="lazy"
      decoding="async"
      style={{ width: size, height: size }}
      className={`shrink-0 rounded-[24%] object-cover ${className}`}
    />
  )
}
