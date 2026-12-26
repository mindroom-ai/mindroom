// Painted stock avatars from mindroom-ai/assets, resized to 400px WebP in public/avatars.
export type AvatarName =
  | 'builder'
  | 'data'
  | 'email'
  | 'general'
  | 'helper'
  | 'home'
  | 'mind'
  | 'news'
  | 'planner'
  | 'research'
  | 'router'
  | 'summary'
  | 'writer'

export function AgentAvatar({ name, size }: { name: AvatarName; size: number }) {
  return (
    <img
      src={`/avatars/${name}.webp`}
      alt=""
      width={size}
      height={size}
      loading="lazy"
      decoding="async"
      style={{ width: size, height: size }}
      className="shrink-0 rounded-[24%] object-cover"
    />
  )
}
