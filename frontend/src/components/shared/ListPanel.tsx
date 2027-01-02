import React, { ReactNode, useRef, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Plus, Search, Check, X, LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { sharedStyles } from "./styles";
import { EmptyState } from "./EmptyState";

export interface ListItem {
  /**
   * Unique identifier for the item
   */
  id: string;
  /**
   * Display name/title of the item
   */
  display_name: string;
  /**
   * Additional data that can be used for filtering or display
   */
  [key: string]: unknown;
}

export interface ListPanelProps<T extends ListItem> {
  /**
   * Panel title
   */
  title: string;
  /**
   * Icon for the panel header
   */
  icon?: LucideIcon;
  /**
   * Array of items to display
   */
  items: T[];
  /**
   * ID of the currently selected item
   */
  selectedId?: string;
  /**
   * Function to handle item creation
   */
  onCreateItem?: (name: string) => void | boolean | Promise<void | boolean>;
  /**
   * Function to render each item, including accessible selection controls
   */
  renderItem: (item: T, isSelected: boolean) => ReactNode;
  /**
   * Custom search filter function
   */
  searchFilter?: (item: T, searchTerm: string) => boolean;
  /**
   * Placeholder text for search input
   */
  searchPlaceholder?: string;
  /**
   * Text for the create button
   */
  createButtonText?: string;
  /**
   * Placeholder for the inline creation input
   */
  createPlaceholder?: string;
  /**
   * Icon for empty state
   */
  emptyIcon?: LucideIcon;
  /**
   * Empty state message
   */
  emptyMessage?: string;
  /**
   * Empty state subtitle
   */
  emptySubtitle?: string;
  /**
   * Additional CSS classes
   */
  className?: string;
}

/**
 * Default search filter function
 */
function defaultSearchFilter<T extends ListItem>(
  item: T,
  searchTerm: string,
): boolean {
  const term = searchTerm.toLowerCase();
  return (
    item.display_name.toLowerCase().includes(term) ||
    (typeof item.description === "string" &&
      item.description.toLowerCase().includes(term)) ||
    (typeof item.role === "string" && item.role.toLowerCase().includes(term))
  );
}

/**
 * Reusable list sidebar component with consistent header, search, item rendering, and creation
 */
export function ListPanel<T extends ListItem>({
  title,
  icon: Icon,
  items,
  selectedId,
  onCreateItem,
  renderItem,
  searchFilter = defaultSearchFilter,
  searchPlaceholder,
  createButtonText = "Add",
  createPlaceholder,
  emptyIcon: EmptyIcon,
  emptyMessage = "No items found",
  emptySubtitle,
  className = "",
}: ListPanelProps<T>) {
  const [searchTerm, setSearchTerm] = useState("");
  const [isCreating, setIsCreating] = useState(false);
  const [newItemName, setNewItemName] = useState("");
  const [isSubmittingCreate, setIsSubmittingCreate] = useState(false);
  const createInFlightRef = useRef(false);

  const filteredItems = items.filter((item) => searchFilter(item, searchTerm));

  const handleCreateItem = async () => {
    const name = newItemName.trim();
    if (!onCreateItem || !name || createInFlightRef.current) return;

    createInFlightRef.current = true;
    setIsSubmittingCreate(true);

    try {
      if ((await onCreateItem(name)) !== false) {
        setNewItemName("");
        setIsCreating(false);
      }
    } finally {
      createInFlightRef.current = false;
      setIsSubmittingCreate(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (isSubmittingCreate) return;

    if (e.key === "Enter") {
      void handleCreateItem();
    } else if (e.key === "Escape") {
      setIsCreating(false);
      setNewItemName("");
    }
  };

  const containerClass = sharedStyles.panel.container;
  const headerClass = sharedStyles.panel.header;
  const contentClass = sharedStyles.panel.content;

  const headerContent = (
    <>
      <div className={sharedStyles.header.titleContainer}>
        <CardTitle
          className={Icon ? sharedStyles.header.titleWithIcon : undefined}
        >
          {Icon && <Icon className="h-5 w-5" />}
          {title}
        </CardTitle>
        {onCreateItem && (
          <Button
            size="sm"
            variant="default"
            disabled={isSubmittingCreate}
            onClick={() => setIsCreating(true)}
            className={sharedStyles.header.createButton}
            data-testid="create-button"
          >
            <Plus className="h-4 w-4 mr-1" />
            {createButtonText}
          </Button>
        )}
      </div>
      <div className={`${sharedStyles.search.container} mt-3`}>
        <Search className={sharedStyles.search.icon} />
        <Input
          placeholder={searchPlaceholder || `Search ${title.toLowerCase()}...`}
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          className={sharedStyles.search.input}
        />
      </div>
    </>
  );

  const contentArea = (
    <div className={contentClass}>
      {/* Inline creation form */}
      {isCreating && onCreateItem && (
        <Card className={sharedStyles.creation.container}>
          <CardContent className={sharedStyles.creation.content}>
            <div className={sharedStyles.creation.inputContainer}>
              <Input
                placeholder={
                  createPlaceholder || `${title.slice(0, -1)} name...`
                }
                value={newItemName}
                onChange={(e) => setNewItemName(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={isSubmittingCreate}
                autoFocus
                className={sharedStyles.creation.input}
              />
              <Button
                size="sm"
                onClick={() => void handleCreateItem()}
                variant="default"
                disabled={isSubmittingCreate || !newItemName.trim()}
                data-testid="form-create-button"
              >
                <Check className="h-4 w-4" />
              </Button>
              <Button
                size="sm"
                onClick={() => {
                  setIsCreating(false);
                  setNewItemName("");
                }}
                variant="ghost"
                disabled={isSubmittingCreate}
                data-testid="form-cancel-button"
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Empty state */}
      {filteredItems.length === 0 && !isCreating && EmptyIcon && (
        <EmptyState
          icon={EmptyIcon}
          title={emptyMessage}
          subtitle={
            emptySubtitle || `Click "${createButtonText}" to create one`
          }
        />
      )}

      {/* Items list */}
      {filteredItems.length > 0 && (
        <div className={sharedStyles.list.containerWithSpacing}>
          {filteredItems.map((item) => (
            <div key={item.id}>{renderItem(item, selectedId === item.id)}</div>
          ))}
        </div>
      )}
    </div>
  );

  return (
    <Card className={cn(containerClass, className)}>
      <CardHeader className={headerClass}>{headerContent}</CardHeader>
      {contentArea}
    </Card>
  );
}
