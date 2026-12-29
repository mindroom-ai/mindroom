const imageClass = 'absolute inset-0 size-full object-cover'

export function PaintedHouse() {
  return (
    <div className="relative -mt-[40px] aspect-[1284/1437] [mask-image:linear-gradient(transparent,#000_9%)] sm:float-right sm:-mt-[24px] sm:h-[600px] sm:aspect-[3260/1610] lg:absolute lg:right-0 lg:bottom-0 lg:mt-0 lg:h-[min(100%,55vw_+_1rem)]">
      <picture>
        <source media="(min-width: 40rem)" srcSet="/house/day.avif" />
        <img
          src="/house/day-tall.avif"
          alt="A painted house of glass and timber by the sea, in the shape of the M in MindRoom’s logo: two towers of lit rooms, with a golden library hanging between them"
          fetchPriority="high"
          className={`${imageClass} dark:opacity-0 motion-safe:dark:transition-opacity motion-safe:dark:delay-1200 motion-safe:dark:duration-0`}
        />
      </picture>
      <picture>
        <source media="(min-width: 40rem)" srcSet="/house/night.avif" />
        <img src="/house/night-tall.avif" alt="" fetchPriority="low" className={`${imageClass} opacity-0 motion-safe:transition-opacity motion-safe:duration-1200 dark:opacity-100`} />
      </picture>
    </div>
  )
}
