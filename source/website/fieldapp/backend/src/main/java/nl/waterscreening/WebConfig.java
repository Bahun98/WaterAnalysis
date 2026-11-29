package nl.waterscreening;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.servlet.config.annotation.CorsRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

/** Lets "ng serve" (port 4200) call the API during development. The built site is served from the same origin. */
@Configuration
public class WebConfig implements WebMvcConfigurer {
    private final String origin;

    public WebConfig(@Value("${ranking.cors-origin}") String origin) {
        this.origin = origin;
    }

    @Override
    public void addCorsMappings(CorsRegistry registry) {
        registry.addMapping("/api/**").allowedOrigins(origin).allowedMethods("GET");
    }
}
